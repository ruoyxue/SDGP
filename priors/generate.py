"""Build the two SDGP risk tables from the joint training LMDB."""

import argparse
import json
import pickle
from collections import Counter
from contextlib import closing
from pathlib import Path

import lmdb

from tokenizer.vocab import Vocabulary


MAX_FRAMES = 500
MIN_SUPPORT = 100
MIN_RATIO = 5.0
DOMAINS = (0, 1)  # MuAViC, AVSpeech


def read_tokens(train, lang):
    """Round-trip transcripts through the same tokenizer as in training."""
    vocab = Vocabulary(lang)
    sentences = {domain: [] for domain in DOMAINS}

    with closing(lmdb.open(str(train), readonly=True, lock=False)) as env, env.begin() as txn:
        for key, value in txn.cursor():
            if not key.isdigit():
                continue

            row = pickle.loads(value)
            if row["length"] > MAX_FRAMES:
                continue

            ids = [int(i) for i in row["word_chinese_token"].split()]
            text = " ".join(vocab.decode(ids).split())
            tokens = tuple(vocab.encode(text))
            if tokens and vocab.unk_id not in tokens:
                sentences[int(row["genre_id"])].append(tokens)

    for domain, samples in sentences.items():
        if not samples:
            raise ValueError(f"No usable training examples for domain {domain}")
        print(f"Domain {domain}: {len(samples)} transcripts")
    return sentences


def mask(window, index):
    return window[:index], window[index + 1 :]


def candidates(source, target, index):
    """Return enriched tokens at the masked position of a training n-gram."""
    # Only contexts with a frequent source pair can pass the support threshold.
    # Include *all* their continuations in the smoothing denominators.
    contexts = {mask(window, index): {} for window, count in source.items() if count >= MIN_SUPPORT}
    for domain, counts in enumerate((source, target)):
        for window, count in counts.items():
            options = contexts.get(mask(window, index))
            if options is not None:
                options.setdefault(window[index], [0, 0])[domain] = count

    for context, options in contexts.items():
        # Add-one smoothing over the union of both domains' observed candidates.
        src_total = sum(cs + 1 for cs, _ in options.values())
        tgt_total = sum(ct + 1 for _, ct in options.values())
        selected = []
        for token, (cs, ct) in options.items():
            if cs < MIN_SUPPORT:
                continue
            ratio = ((cs + 1) / src_total) / ((ct + 1) / tgt_total)
            if ratio >= MIN_RATIO:
                selected.append([token, ratio, cs, ct])

        if selected:
            selected.sort(key=lambda item: (item[1], item[2]), reverse=True)
            yield context, selected


def key_for(tokens):
    return "_".join(map(str, tokens))


def build_tables(sentences):
    tables = {mode: {domain: {} for domain in DOMAINS} for mode in ("ctc", "seq2seq")}
    for n in (2, 3, 4):
        counts = {
            domain: Counter(
                sentence[i : i + n]
                for sentence in sentences[domain]
                for i in range(len(sentence) - n + 1)
            )
            for domain in DOMAINS
        }
        for target in DOMAINS:
            source = 1 - target
            for index in range(n):
                shape = f"{index}_{n - index - 1}"
                for (left, right), items in candidates(counts[source], counts[target], index):
                    context = f"{key_for(left)}|_|{key_for(right)}"
                    tables["ctc"][target].setdefault(shape, {})[context] = items
                    # Predicting the last token is precisely the decoder's prefix case.
                    if not right:
                        group = tables["seq2seq"][target].setdefault(str(index), {})
                        group[key_for(left)] = items
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("es", "fr"), required=True)
    parser.add_argument("--train", type=Path, required=True, help="Trusted training LMDB")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tables = build_tables(read_tokens(args.train, args.lang))
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, priors in tables.items():
        data = {
            "meta": {
                "mode": mode,
                "language": args.lang,
                "max_frames": MAX_FRAMES,
                "min_pair_src": MIN_SUPPORT,
                "ratio_thr": MIN_RATIO,
                "alpha": 1,
            },
            "by_tgt": {key: {"risk_table": prior} for key, prior in priors.items()},
        }
        path = args.output / f"token_prior_{mode}.json"
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
