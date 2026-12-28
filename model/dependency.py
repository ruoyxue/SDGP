"""Score the model's reliance on source-favored, incorrect token candidates."""

import json
from pathlib import Path

import torch


def parse_ids(key):
    return tuple(map(int, key.split("_"))) if key else ()


class RiskTable:
    """Map a meta-test domain and a pair of token contexts to risky candidates."""

    def __init__(self, token_prior_json, mode):
        raw = json.loads(Path(token_prior_json).read_text(encoding="utf-8"))
        if mode not in ("seq2seq", "ctc") or raw.get("meta", {}).get("mode", mode) != mode:
            raise ValueError(f"Expected {mode} priors in {token_prior_json}")

        self.domains = {}
        for domain, data in raw["by_tgt"].items():
            groups = {}
            for name, entries in data["risk_table"].items():
                shape = (int(name), 0) if mode == "seq2seq" else parse_ids(name)
                groups[shape] = {}
                for key, candidates in entries.items():
                    left, _, right = key.partition("|_|")
                    context = parse_ids(left), parse_ids(right)
                    # Ratios select dependencies offline. Each match has unit weight.
                    groups[shape][context] = [int(item[0]) for item in candidates]
            self.domains[str(domain)] = groups

    def match(self, domain, tokens, position, target):
        """Count each wrong candidate once even when several contexts match."""
        found = set()
        for (left, right), table in self.domains[str(domain)].items():
            if position < left or (right and position + right >= len(tokens)):
                continue
            context = (
                tokens[position - left : position],
                tokens[position + 1 : position + 1 + right],
            )
            found.update(table.get(context, ()))
        found.discard(target)
        return sorted(found)


def probabilities(logits):
    """Mask blank only while scoring, keeping recognition and alignment intact."""
    logits = logits.float().clone()
    logits[..., 0] = -torch.inf
    return logits.softmax(dim=-1)


def decoder_dependency(logits, ys_in_pad, label_pad, prior, domain):
    """Mean candidate probability at decoder positions with a matching prefix."""
    inputs, targets = torch.stack((ys_in_pad, label_pad)).tolist()
    matches = []
    for b, labels in enumerate(targets):
        tokens = tuple(inputs[b][1:])  # Skip the initial start symbol.
        for i, label in enumerate(labels):
            if label == -1:
                continue
            for token in prior.match(domain, tokens, i, label):
                matches.append((b, i, token))

    if not matches:
        return logits[:0].sum()

    probs = probabilities(logits)
    batch, position, candidate = torch.tensor(matches, device=logits.device).unbind(1)
    return probs[batch, position, candidate].mean()


def token_spans(alignment, tokens, blank_id):
    """Find the nonblank frame interval for each reference token."""
    spans = []
    frame = 0
    for token in tokens:
        while frame < len(alignment) and alignment[frame] == blank_id:
            frame += 1
        while frame < len(alignment) and alignment[frame] != token:
            frame += 1
        if frame == len(alignment):
            return None

        start = frame
        while frame < len(alignment) and alignment[frame] == token:
            frame += 1
        spans.append((start, frame))
    return spans


def ctc_dependency(ctc_logits, ys_pad, ilens, ctc_module, prior, domain):
    """Average within each aligned token span, then over matched wrong candidates."""
    labels = ys_pad.reshape(len(ilens), -1)
    alignments = ctc_module.forced_align_batch(ctc_logits, labels, ilens)

    # Batch all the differentiable lookups. Each span contributes one value
    # per candidate, regardless of the number of frames aligned to that token.
    frames, batches, candidates, durations = [], [], [], []
    count = 0
    for b, (row, alignment) in enumerate(zip(labels.tolist(), alignments)):
        tokens = tuple(token for token in row if token != -1)
        spans = token_spans(alignment, tokens, 0)
        if spans is None:
            continue

        for i, (start, end) in enumerate(spans):
            for token in prior.match(domain, tokens, i, tokens[i]):
                count += 1
                length = end - start
                frames.extend(range(start, end))
                batches.extend([b] * length)
                candidates.extend([token] * length)
                durations.extend([length] * length)

    if not count:
        return ctc_logits[:0].sum()

    probs = probabilities(ctc_logits)
    t, b, v, duration = torch.tensor([frames, batches, candidates, durations], device=probs.device)
    return (probs[t, b, v] / duration).sum() / count
