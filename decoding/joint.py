"""Joint CTC and attention decoding for one video at a time."""

import torch

from .batch_beam_search import BatchBeamSearch
from .ctc import CTCPrefixScorer
from .scorer_interface import BatchScorerInterface


class DecoderScorer(BatchScorerInterface):
    """Cache each layer's output for the surviving hypotheses."""

    def __init__(self, decoder):
        self.decoder = decoder

    def batch_score(self, ys, states, xs):
        decoder = self.decoder
        x = decoder.embed_tokens(ys)
        mask = ys.new_ones((1, 1, 1, ys.size(1)), dtype=torch.bool)
        valid = mask[..., :1]
        cache = []
        for i, layer in enumerate(decoder.decoders):
            y = layer.norm1(x)
            x = x[:, -1:] + layer.self_attn(y[:, -1:], y, mask)
            x = x + layer.src_attn(layer.norm2(x), xs, valid)
            x = x + layer.feed_forward(layer.norm3(x))
            if states[0] is not None:
                previous = torch.stack([state[i] for state in states])
                x = torch.cat((previous, x), dim=1)
            cache.append(x)

        logits = decoder.output_layer(decoder.after_norm(x[:, -1]))
        return logits.log_softmax(-1), list(zip(*cache))


@torch.inference_mode()
def recognize(model, batch, config):
    weight = config["ctc_weight"]
    search = BatchBeamSearch(
        beam_size=config["beam"],
        vocab_size=model.eos + 1,
        weights={"decoder": 1.0 - weight, "ctc": weight},
        scorers={
            "decoder": DecoderScorer(model.decoder),
            "ctc": CTCPrefixScorer(model.ctc, model.eos),
        },
        sos=model.eos,
        eos=model.eos,
        pre_beam_score_key=None if weight == 1.0 else "decoder",
    )

    def decode(video):
        features, _ = model.encode(video, batch["lengths"])
        return search(features.squeeze(0))

    video = batch["video"]
    hyps = decode(video)
    if config["tta"]:
        hyps.extend(decode(video.flip(-1)))
        hyps.sort(key=lambda hyp: hyp.score, reverse=True)
    return hyps[0].yseq[1:].tolist() if hyps else []
