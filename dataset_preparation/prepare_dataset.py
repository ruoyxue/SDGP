"""Build SDGP LMDBs from 25 fps, 96x96 lip clips and matching UTF-8 transcripts."""

import argparse
import pickle
import re
import sys
import unicodedata
from contextlib import closing
from pathlib import Path

import cv2
import lmdb
from tqdm import tqdm
from turbojpeg import TurboJPEG

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tokenizer.vocab import Vocabulary


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"['’‘ʼ‐‑-]", "", text)
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def read_video(path, jpeg):
    video = cv2.VideoCapture(str(path))
    frames = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            frames.append(jpeg.encode(frame))
    finally:
        video.release()
    return frames


def build(sources, output, vocab, jpeg):
    if output.exists():
        raise FileExistsError(output)

    lengths, domains = [], []
    temp = output.with_name(output.name + ".partial")
    temp.mkdir(parents=True)
    with closing(lmdb.open(str(temp), map_size=1 << 40)) as db:
        for folder, domain in sources:
            start = len(lengths)
            for path in tqdm(folder.glob("*.mp4"), desc=str(folder)):
                transcript = path.with_suffix(".txt")
                if not transcript.is_file():
                    continue
                text = normalize(transcript.read_text(encoding="utf-8-sig"))
                if not text:
                    continue
                frames = read_video(path, jpeg)
                if not frames:
                    continue

                record = {
                    "video": frames,
                    "length": len(frames),
                    "word_chinese_token": " ".join(map(str, vocab.encode(text))),
                    "genre_id": domain,
                }
                with db.begin(write=True) as txn:
                    txn.put(str(len(lengths)).encode(), pickle.dumps(record))
                lengths.append(len(frames))
                domains.append(domain)

            if len(lengths) == start:
                raise ValueError(f"No usable MP4/TXT pairs in {folder}")

    (temp / "length.pkl").write_bytes(pickle.dumps(lengths))
    (temp / "genre_id.pkl").write_bytes(pickle.dumps(domains))
    temp.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["es", "fr"], required=True)
    parser.add_argument("--root", type=Path, required=True, help="Processed lip directory")
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()

    lang = args.lang
    vocab = Vocabulary(lang)
    jpeg = TurboJPEG()
    muavic = args.root / "muavic" / lang
    avspeech = args.root / "AVSpeech" / lang
    visper = args.root / "ViSpeR-Wild" / lang

    build([(muavic / "train", 0), (avspeech / "train", 1)],
          args.output / "muavic-avspeech" / lang / "train", vocab, jpeg)
    build([(muavic / "val", 0)], args.output / "muavic" / lang / "val", vocab, jpeg)
    build([(visper / "test", 2)], args.output / "ViSpeR-Wild" / lang / "test", vocab, jpeg)
