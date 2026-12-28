"""Single-utterance joint decoding with a batched beam.

CTC prefix scoring adapted from ESPnet (Apache 2.0).
Copyright 2018 Mitsubishi Electric Research Labs (Takaaki Hori).
"""

import torch


def extend_ctc(logp, prefixes, candidates, state):
    """Score extensions using the CTC forward variables for each live prefix."""
    total, blank = state
    repeats = candidates == prefixes[:, -1:]
    transitions = torch.where(repeats, blank[..., None], total[..., None])
    emissions = logp[:, candidates]

    # A repeated token may extend the prefix only after a blank.
    first = torch.full_like(emissions, -torch.inf)
    if prefixes.size(1) == 1:
        first[0] = emissions[0]
    first[1:] = transitions[:-1] + emissions[1:]

    new_total = torch.empty_like(first)
    new_blank = torch.full_like(first, -torch.inf)
    nonblank = new_total[0] = first[0]
    for t in range(1, len(logp)):
        nonblank = torch.logaddexp(nonblank + emissions[t], first[t])
        new_blank[t] = new_total[t - 1] + logp[t, 0]
        new_total[t] = torch.logaddexp(nonblank, new_blank[t])

    return first.logsumexp(0), (new_total, new_blank)


def beam_search(model, video, lengths, beam, ctc_weight):
    features, valid = model.encode(video, lengths)
    logp = model.ctc.ctc_lo(features[0]).float().log_softmax(-1)
    eos = model.eos
    blank = logp[:, :1].cumsum(0)
    state = (blank, blank)
    prefixes = lengths.new_full((1, 1), eos)
    attn_scores = logp.new_zeros(1)
    best_score, best_ids = -float("inf"), []
    ended = {}

    for step in range(len(logp)):
        logits = model.decoder(prefixes, features, valid)
        next_scores = logits[:, -1].float().log_softmax(-1)
        # Shortlist with the decoder, then explicitly score the end symbol.
        next_scores[:, 0] = -torch.inf
        count = min(int(beam * 1.5), eos - 1)
        candidates = next_scores.topk(count, dim=1).indices
        ctc, extended = extend_ctc(logp, prefixes, candidates, state)
        ctc = ctc.masked_fill(candidates == eos, -torch.inf)
        candidates = torch.nn.functional.pad(candidates, (0, 1), value=eos)
        ctc = torch.cat((ctc, state[0][-1, :, None]), dim=1)

        attn = attn_scores[:, None] + next_scores.gather(1, candidates)
        scores = (1 - ctc_weight) * attn + ctc_weight * ctc
        values, indices = scores.flatten().topk(min(beam, scores.numel()))
        parent, column = indices // candidates.size(1), indices % candidates.size(1)
        tokens = candidates[parent, column]
        sequences = torch.cat((prefixes[parent], tokens[:, None]), dim=1)
        finished = tokens == eos
        if step == len(logp) - 1:
            finished.fill_(True)

        if finished.any():
            i = finished.nonzero()[0, 0]
            ended[step + 2] = values[i].item()
            if ended[step + 2] > best_score:
                best_score = ended[step + 2]
                best_ids = sequences[i, 1:].tolist()

        live = ~finished & values.isfinite()
        if not live.any() or all(
            ended.get(step - n, float("inf")) < best_score - 10 for n in range(3)
        ):
            break
        prefixes = sequences[live]
        parent, column = parent[live], column[live]
        attn_scores = attn[parent, column]
        state = tuple(x[:, parent, column] for x in extended)

    return best_score, best_ids


@torch.inference_mode()
def recognize(model, batch, config):
    """Select the higher scoring hypothesis across the original and flipped views."""
    video = batch["video"]
    views = [video, video.flip(-1)] if config["tta"] else [video]
    hyps = [
        beam_search(model, view, batch["lengths"], config["beam"], config["ctc_weight"])
        for view in views
    ]
    return max(hyps, key=lambda hyp: hyp[0])[1]
