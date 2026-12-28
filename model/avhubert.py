"""Video-only AV-HuBERT Base with joint CTC and autoregressive supervision."""

import torch
from torch import nn

from .ctc import CTC
from .decoder import Decoder, decoder_targets, smoothed_loss
from .dependency import (
    RiskTable,
    decoder_dependency,
    ctc_dependency,
)
from .encoder import (
    AVHubertVideoConfig,
    AVHubertVideoEncoderMinimal,
    load_avhubert_video_checkpoint,
)


class AVHubert(nn.Module):
    def __init__(self, vocab_size, pretrained=None, prior_dir=None):
        super().__init__()
        cfg = AVHubertVideoConfig()
        self.encoder = AVHubertVideoEncoderMinimal(cfg)
        if pretrained:
            load_avhubert_video_checkpoint(self.encoder, pretrained)

        self.ctc = CTC(cfg.encoder_embed_dim, vocab_size)
        self.decoder = Decoder(vocab_size)
        self.eos = vocab_size - 1
        if prior_dir:
            self.priors = {
                mode: RiskTable(prior_dir / f"token_prior_{mode}.json", mode)
                for mode in ("ctc", "seq2seq")
            }

    def encode(self, video, lengths):
        valid = torch.arange(video.size(1), device=video.device) < lengths[:, None]
        source = {"video": video.transpose(1, 2).contiguous()}
        features, _ = self.encoder.extract_finetune(source, padding_mask=~valid)
        return features, valid

    def forward(self, video, lengths, labels, domain=None):
        features, valid = self.encode(video, lengths)
        with torch.autocast(video.device.type, enabled=False):
            ctc_loss, logits = self.ctc(features.float(), lengths, labels)

        inputs, targets = decoder_targets(labels, self.eos)
        predictions = self.decoder(inputs, features, valid).float()
        ce_loss = smoothed_loss(predictions, targets)
        loss = 0.1 * ctc_loss + 0.9 * ce_loss

        # The dependency score is measured only on the held-out source.
        if domain is None:
            return loss, None

        ctc_score = ctc_dependency(logits, labels, lengths, self.ctc, self.priors["ctc"], domain)
        decoder_score = decoder_dependency(
            predictions, inputs, targets, self.priors["seq2seq"], domain
        )
        return loss, 0.1 * ctc_score + 0.9 * decoder_score
