"""CTC training and batched Viterbi alignment."""

import numpy as np
import torch
from torch import nn


class CTC(nn.Module):
    def __init__(self, width, vocab_size):
        super().__init__()
        self.dropout = nn.Dropout(0.1)
        self.ctc_lo = nn.Linear(width, vocab_size)
        self.loss = nn.CTCLoss(reduction="sum", zero_infinity=True)

    def log_softmax(self, features):
        return self.ctc_lo(features).log_softmax(dim=-1)

    def forward(self, features, lengths, labels):
        logits = self.ctc_lo(self.dropout(features)).transpose(0, 1)
        valid = labels != -1
        loss = self.loss(logits.log_softmax(-1), labels[valid], lengths, valid.sum(1))
        return loss / len(labels), logits

    @staticmethod
    @torch.no_grad()
    def forced_align_batch(logits, labels, lengths, blank_id=0):
        """Recover the best path through blank-interleaved reference states."""
        logp = logits.log_softmax(-1).cpu().numpy()
        labels = labels.cpu().numpy()
        lengths = lengths.cpu().numpy()
        time, batch, _ = logp.shape
        rows = np.arange(batch)
        end = 2 * (labels != -1).sum(1)
        states = np.full((batch, 2 * labels.shape[1] + 1), blank_id)
        states[:, 1::2] = labels
        # A transition may skip a blank only between distinct tokens.
        skip = np.zeros_like(states, dtype=bool)
        skip[:, 3::2] = labels[:, 1:] != labels[:, :-1]

        scores = np.full(states.shape, -np.inf, dtype=logp.dtype)
        scores[:, 0] = 0
        back = np.zeros((time, *states.shape), dtype=np.uint8)
        final = np.zeros(batch, dtype=int)
        for t in range(time):
            options = np.full((3, *states.shape), -np.inf, dtype=logp.dtype)
            options[0] = scores
            options[1, :, 1:] = scores[:, :-1]
            options[2, :, 2:] = scores[:, :-2]
            options[2, ~skip] = -np.inf
            back[t] = options.argmax(0)
            scores = options.max(0) + logp[t, rows[:, None], states]
            done = lengths == t + 1
            last_is_blank = scores[rows, end] > scores[rows, end - 1]
            final[done] = (end - 1 + last_is_blank)[done]

        paths = []
        for i, size in enumerate(lengths):
            path = np.empty(size, dtype=int)
            state = final[i]
            for t in reversed(range(size)):
                path[t] = states[i, state]
                state -= back[t, i, state]
            paths.append(path)
        return paths
