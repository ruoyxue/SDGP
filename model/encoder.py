"""AV-HuBERT Base video encoder with checkpoint-compatible parameter names."""

import pickle
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import weight_norm

from .resnet import ResEncoder


@dataclass
class AVHubertVideoConfig:
    encoder_layers: int = 12
    encoder_embed_dim: int = 768
    encoder_ffn_embed_dim: int = 3072
    encoder_attention_heads: int = 12
    dropout: float = 0.1
    attention_dropout: float = 0.1
    dropout_input: float = 0.1
    dropout_features: float = 0.1
    conv_pos: int = 128
    conv_pos_groups: int = 16


class VideoFeatures(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.resnet = ResEncoder()
        self.proj = nn.Linear(512, width)

    def forward(self, video):
        x = self.resnet(video).transpose(1, 2)
        return self.proj(x).transpose(1, 2)


class PositionalConvEmbedding(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.encoder_embed_dim
        conv = nn.Conv1d(
            width, width, cfg.conv_pos, padding=cfg.conv_pos // 2, groups=cfg.conv_pos_groups
        )
        # Fairseq checkpoints store the normalization as weight_g and weight_v.
        self.conv = weight_norm(conv, dim=2)

    def forward(self, x):
        positions = self.conv(x.transpose(1, 2))
        # The even-width kernel produces an extra position on the right.
        return F.gelu(positions[:, :, : x.size(1)]).transpose(1, 2)


class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.encoder_embed_dim
        self.num_heads = cfg.encoder_attention_heads
        self.head_dim = width // self.num_heads
        self.dropout = cfg.attention_dropout
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)

    def _split_heads(self, x):
        batch, time, _ = x.shape
        return x.view(batch, time, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, x, padding_mask):
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        scores = (q * self.head_dim**-0.5) @ k.transpose(-2, -1)
        if padding_mask is not None:
            scores = scores.masked_fill(padding_mask[:, None, None, :].bool(), -torch.inf)

        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        weights = F.dropout(weights, self.dropout, self.training)
        output = (weights @ v).transpose(1, 2).contiguous().view_as(x)
        return self.out_proj(output)


class EncoderLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg.encoder_embed_dim
        self.self_attn = SelfAttention(cfg)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        self.final_layer_norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, cfg.encoder_ffn_embed_dim)
        self.fc2 = nn.Linear(cfg.encoder_ffn_embed_dim, width)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, padding_mask):
        attended = self.self_attn(self.self_attn_layer_norm(x), padding_mask)
        x = x + self.dropout(attended)
        hidden = F.gelu(self.fc1(self.final_layer_norm(x)))
        return x + self.dropout(self.fc2(hidden))


class TransformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.dropout = nn.Dropout(cfg.dropout)
        self.pos_conv = PositionalConvEmbedding(cfg)
        self.layer_norm = nn.LayerNorm(cfg.encoder_embed_dim)
        self.layers = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.encoder_layers))

    def forward(self, x, padding_mask):
        x = self.dropout(x + self.pos_conv(x))
        for layer in self.layers:
            x = layer(x, padding_mask)
        return self.layer_norm(x)


class AVHubertVideoEncoderMinimal(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.encoder_embed_dim = cfg.encoder_embed_dim
        width = self.encoder_embed_dim
        self.feature_extractor_video = VideoFeatures(width)
        self.layer_norm = nn.LayerNorm(2 * width)
        self.post_extract_proj = nn.Linear(2 * width, width)
        self.dropout_input = nn.Dropout(cfg.dropout_input)
        self.dropout_features = nn.Dropout(cfg.dropout_features)
        self.encoder = TransformerEncoder(cfg)

    def extract_finetune(self, source, padding_mask=None):
        """Return frame features [batch, time, width] and the input padding mask."""
        if source.get("audio") is not None:
            raise ValueError("The encoder accepts video only.")

        video = self.feature_extractor_video(source["video"])
        # The pretrained projection expects audio channels before video channels.
        x = torch.cat((torch.zeros_like(video), video), dim=1).transpose(1, 2)
        x = self.post_extract_proj(self.layer_norm(x))
        x = self.dropout_input(x)
        # Preserve the dropout RNG sequence of the original fine-tuning code.
        if self.training:
            self.dropout_features(x)
        return self.encoder(x, padding_mask), padding_mask


class PretrainPickle:
    """The official checkpoint embeds an unused Fairseq label dictionary."""

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("fairseq.data.dictionary", "Dictionary"):
                return SimpleNamespace
            return super().find_class(module, name)


def load_avhubert_video_checkpoint(model, checkpoint_path):
    """Load the video path from a trusted AV-HuBERT pretraining checkpoint."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", pickle_module=PretrainPickle, weights_only=False
    )
    state = checkpoint.get("model", checkpoint)
    keep = ("feature_extractor_video.", "layer_norm.", "post_extract_proj.", "encoder.")
    video_state = {}
    for name, value in state.items():
        if name.startswith(keep):
            name = name.replace("encoder.pos_conv.0.", "encoder.pos_conv.conv.")
            video_state[name] = value

    return model.load_state_dict(video_state, strict=True)
