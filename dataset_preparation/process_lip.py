"""Extract aligned 96x96 mouth crops from paired 25 fps MP4/TXT clips."""

import argparse
import inspect
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from ibug.face_alignment import FANPredictor
from ibug.face_detection import RetinaFacePredictor
from tqdm import tqdm


STABLE = [28, 33, 36, 39, 42, 45, 48, 54]
REFERENCE = np.load(Path(__file__).with_name("20words_mean_face.npy"))[STABLE]


def read_clip(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 25) > 0.01:
            raise ValueError("Expected a readable 25 fps clip")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise ValueError("Empty clip")
    return np.stack(frames)


class Detector:
    def __init__(self, device, batch_size):
        self.face = RetinaFacePredictor(device=device, threshold=0.8,
                                        model=RetinaFacePredictor.get_model("resnet50"))
        self.fan = FANPredictor(device=device)
        self.batch_size = batch_size
        # The optimized predictors expose their single-frame path via old=True.
        self.batch_face = "old" in inspect.signature(self.face.__call__).parameters
        self.batch_fan = "old" in inspect.signature(self.fan.__call__).parameters

    @torch.inference_mode()
    def __call__(self, frames, boxes=None):
        points = [None] * len(frames)
        for start in range(0, len(frames), self.batch_size):
            batch = frames[start:start + self.batch_size]
            if boxes is not None:
                faces = boxes[start:start + len(batch)]
            else:
                bgr = np.ascontiguousarray(batch[..., ::-1])
                if self.batch_face:
                    faces = self.face(bgr, rgb=False)
                else:
                    faces = [self.face(frame, rgb=False) for frame in bgr]

            indices, selected = [], []
            for i, candidates in enumerate(faces):
                if len(candidates):
                    box = max(candidates, key=lambda b: (b[2] - b[0]) + (b[3] - b[1]))
                    indices.append(i)
                    selected.append(box[:4])

            if not indices:
                continue
            if self.batch_fan:
                landmarks, _ = self.fan(batch[indices], np.array(selected)[:, None], rgb=True)
                for i, lm in zip(indices, landmarks):
                    points[start + i] = lm
            else:
                for i, box in zip(indices, selected):
                    points[start + i] = self.fan(batch[i], box[None], rgb=True)[0][0]
        return points


def crop_lips(frames, points):
    valid = [i for i, p in enumerate(points) if p is not None]
    if not valid:
        raise ValueError("No face detected")
    for a, b in zip(valid, valid[1:]):
        for i in range(a + 1, b):
            points[i] = points[a] + (i - a) / (b - a) * (points[b] - points[a])

    for i, frame in enumerate(frames):
        lm = points[min(max(i, valid[0]), valid[-1])]
        matrix, _ = cv2.estimateAffinePartial2D(lm[STABLE], REFERENCE, method=cv2.LMEDS)
        if matrix is None:
            raise ValueError("Face alignment failed")
        aligned = cv2.warpAffine(frame, matrix, (256, 256))
        mouth = lm[48:68] @ matrix[:, :2].T + matrix[:, 2]
        x, y = np.rint(mouth.mean(axis=0)).astype(int)
        if not (48 <= x <= 208 and 48 <= y <= 208):
            raise ValueError("Mouth outside aligned frame")
        yield aligned[y-48:y+48, x-48:x+48]


def write_clip(path, crops):
    tmp = path.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 25, (96, 96))
    if not writer.isOpened():
        raise OSError(f"Cannot write {tmp}")
    try:
        for crop in crops:
            writer.write(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    tmp.replace(path)


def process(src, dst, detector, metadata=None):
    if not src.is_dir():
        raise FileNotFoundError(src)
    dst.mkdir(parents=True, exist_ok=True)
    failed = dst / "failed.txt"
    skip = set(failed.read_text(encoding="utf-8").splitlines()) if failed.exists() else set()
    done = {p.stem for p in dst.glob("*.mp4") if p.with_suffix(".txt").is_file()}
    paths = [p for p in src.glob("*.mp4") if p.stem not in skip and p.stem not in done]
    for path in tqdm(paths, desc=str(src)):
        text = path.with_suffix(".txt")
        if not text.is_file():
            tqdm.write(f"Missing {text}")
            continue
        try:
            frames = read_clip(path)
            boxes = None
            if metadata is not None:
                key, index = path.stem.rsplit("_", 1)
                track = metadata[key][int(index)]["bboxs"]
                h, w = frames.shape[1:3]
                boxes = np.asarray(track, np.float32) * np.array([w, h, w, h], np.float32)
                if boxes.shape != (len(frames), 4):
                    raise ValueError("ViSpeR track length mismatch")
                boxes = boxes[:, None]
            points = detector(frames, boxes)
            write_clip(dst / path.name, crop_lips(frames, points))
            shutil.copyfile(text, dst / text.name)
        except (ValueError, cv2.error) as exc:
            (dst / path.with_suffix(".partial.mp4").name).unlink(missing_ok=True)
            tqdm.write(f"{path}: {exc}")
            with failed.open("a", encoding="utf-8") as f:
                print(path.stem, file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("origin"))
    parser.add_argument("--output", type=Path, default=Path("processed_lip"))
    parser.add_argument("--lang", choices=["es", "fr"], required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    cv2.setNumThreads(1)
    detector = Detector(args.device, args.batch_size)
    for name, split in [("muavic", "train"), ("muavic", "valid"),
                        ("AVSpeech", "train"), ("ViSpeR-Wild", "test")]:
        source = args.root / name / args.lang / split
        target = args.output / name / args.lang / ("val" if split == "valid" else split)
        tracks = None
        if name == "ViSpeR-Wild":
            meta = args.root / name / "metadata" / f"{args.lang}_wild.json"
            if meta.exists():
                tracks = json.loads(meta.read_text(encoding="utf-8"))
        process(source, target, detector, tracks)
