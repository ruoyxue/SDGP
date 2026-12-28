"""Autoregressive head adapted from ESPnet (Apache 2.0).
Copyright 2019 Shigeki Karita. Simplified for the joint AV-HuBERT model.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.linear_q = nn.Linear(width, width)
        self.linear_k = nn.Linear(width, width)
        self.linear_v = nn.Linear(width, width)
        self.linear_out = nn.Linear(width, width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, query, memory, valid):
        def split(x):
            return x.view(*x.shape[:2], self.heads, -1).transpose(1, 2)

        q = split(self.linear_q(query))
        k = split(self.linear_k(memory))
        v = split(self.linear_v(memory))
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        weights = scores.masked_fill(~valid, -torch.inf).softmax(-1)
        x = self.dropout(weights) @ v
        return self.linear_out(x.transpose(1, 2).reshape_as(query))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.w_1 = nn.Linear(width, 4 * width)
        self.w_2 = nn.Linear(4 * width, width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.w_2(self.dropout(F.relu(self.w_1(x))))


class DecoderLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attn = Attention(width, heads)
        self.src_attn = Attention(width, heads)
        self.feed_forward = FeedForward(width)
        self.norm1 = nn.LayerNorm(width, eps=1e-12)
        self.norm2 = nn.LayerNorm(width, eps=1e-12)
        self.norm3 = nn.LayerNorm(width, eps=1e-12)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, causal, memory, valid):
        y = self.norm1(x)
        x = x + self.dropout(self.self_attn(y, y, causal))
        x = x + self.dropout(self.src_attn(self.norm2(x), memory, valid))
        return x + self.dropout(self.feed_forward(self.norm3(x)))


class Decoder(nn.Module):
    def __init__(self, vocab_size, width=768, heads=4, layers=6):
        super().__init__()
        # Keep the original experiment's parameter names for checkpoint loading.
        self.embed = nn.Sequential(nn.Embedding(vocab_size, width))
        self.dropout = nn.Dropout(0.1)
        self.decoders = nn.ModuleList(DecoderLayer(width, heads) for _ in range(layers))
        self.after_norm = nn.LayerNorm(width, eps=1e-12)
        self.output_layer = nn.Linear(width, vocab_size)
        nn.init.normal_(self.embed[0].weight, std=width**-0.5)
        self.output_layer.weight = self.embed[0].weight

        freq = torch.arange(0, width, 2) * (-math.log(10000) / width)
        self.register_buffer("frequencies", freq.exp(), persistent=False)

    def embed_tokens(self, tokens):
        length = tokens.size(1)
        positions = torch.arange(length, device=tokens.device)
        angles = positions[:, None] * self.frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        x = self.embed(tokens)
        return self.dropout(x * math.sqrt(x.size(-1)) + encoding)

    def forward(self, tokens, memory, valid):
        x = self.embed_tokens(tokens)
        positions = torch.arange(tokens.size(1), device=tokens.device)
        causal = positions[:, None] >= positions
        for layer in self.decoders:
            x = layer(x, causal, memory, valid[:, None, None, :])
        return self.output_layer(self.after_norm(x))


def decoder_targets(labels, eos):
    """Use the same symbol for start and end, and ignore -1 in the loss."""
    inputs = F.pad(labels, (1, 0), value=eos)
    inputs.masked_fill_(inputs == -1, eos)
    targets = F.pad(labels, (0, 1), value=-1)
    lengths = (labels != -1).sum(1, keepdim=True)
    targets.scatter_(1, lengths, eos)
    return inputs, targets


def smoothed_loss(logits, targets):
    """Label-smoothed KL summed over tokens and averaged over utterances."""
    valid = targets != -1
    logits = logits[valid]
    distribution = torch.full_like(logits, 0.1 / (logits.size(-1) - 1))
    distribution.scatter_(1, targets[valid].unsqueeze(1), 0.9)
    return F.kl_div(logits.log_softmax(-1), distribution, reduction="sum") / len(targets)
