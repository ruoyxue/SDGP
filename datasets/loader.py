"""Video-only LMDB input and frame-budget batching for the two source domains."""

import pickle
from pathlib import Path

import cv2
import lmdb
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler


NORMALIZATION = {"es": (0.4083, 0.2189), "fr": (0.3728, 0.2176)}


class LipDataset(Dataset):
    """Only open trusted datasets. The metadata and LMDB records use pickle."""

    def __init__(self, path):
        self.path = Path(path)
        self.lengths = pickle.loads((self.path / "length.pkl").read_bytes())
        self.env = None

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, index):
        # Each worker opens its own read-only environment on the first access.
        if self.env is None:
            self.env = lmdb.open(str(self.path), readonly=True, lock=False)

        with self.env.begin() as txn:
            record = pickle.loads(txn.get(str(index).encode()))

        frames = [
            cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_GRAYSCALE)
            for frame in record["video"]
        ]
        video = torch.from_numpy(np.stack(frames)).unsqueeze(1)
        # This legacy field stores SentencePiece IDs in both language datasets.
        labels = torch.tensor([int(i) for i in record["word_chinese_token"].split()])
        return video, labels


def collate(samples):
    videos, labels = zip(*samples)
    return {
        "video": pad_sequence(videos, batch_first=True),
        "lengths": torch.tensor([len(v) for v in videos]),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-1),
    }


def time_mask(video, lengths=None, window=10, stride=25):
    """Mask random spans within each clip, never exceeding window/stride."""
    clips = video.unsqueeze(0) if video.ndim == 4 else video
    batch, frames = clips.shape[:2]
    if lengths is None:
        lengths = torch.full((batch,), frames, device=video.device)
    lengths = torch.as_tensor(lengths, device=video.device).reshape(batch, 1)

    # One draw per started stride. Limit the total even for very short clips.
    offsets = torch.arange(0, frames, stride, device=video.device)
    widths = torch.randint(window, (batch, len(offsets)), device=video.device)
    widths = widths * (offsets < lengths)
    budget = lengths * window // stride
    ends = torch.minimum(widths.cumsum(1), budget)
    widths = torch.diff(ends, prepend=torch.zeros_like(lengths))

    starts = (torch.rand_like(widths, dtype=torch.float32) * (lengths - widths + 1)).long()
    t = torch.arange(frames, device=video.device)
    mask = ((t >= starts[..., None]) & (t < (starts + widths)[..., None])).any(dim=1)
    clips.masked_fill_(mask[:, :, None, None, None], 0)


def transform_video(video, language, training, lengths=None):
    """Transform a padded [B, T, 1, H, W] batch on its current device."""
    h, w = video.shape[-2:]
    if training:
        if torch.rand(()) < 0.5:
            video = video.flip(-1)
        top = torch.randint(h - 88 + 1, ()).item()
        left = torch.randint(w - 88 + 1, ()).item()
    else:
        top, left = round((h - 88) / 2), round((w - 88) / 2)

    video = video[..., top : top + 88, left : left + 88].float()
    if training:
        time_mask(video, lengths)

    mean, std = NORMALIZATION[language]
    return video.div_(255).sub_(mean).div_(std)


def pack_batches(indices, lengths, budget):
    """Limit padded cost to batch size times the longest clip."""
    batch = []
    longest = 0
    for i in indices:
        size = lengths[i]
        if size > budget:
            raise ValueError(f"Clip {i} has {size} frames, exceeding the budget of {budget}")
        if (len(batch) + 1) * max(longest, size) > budget:
            yield batch
            batch = []
            longest = 0
        batch.append(i)
        longest = max(longest, size)
    if batch:
        yield batch


class FrameBatches(Sampler):
    def __init__(self, indices, lengths, budget, split, seed):
        self.indices = indices
        self.lengths = lengths
        self.budget = budget
        self.split = split
        self.seed = seed
        self.set_epoch(0)

    def set_epoch(self, epoch):
        rank = dist.get_rank() if dist.is_initialized() else 0
        world = dist.get_world_size() if dist.is_initialized() else 1

        if self.split == "train":
            # Shuffle twice so ending an epoch at the shorter domain is unbiased.
            rng = torch.Generator().manual_seed(self.seed + epoch)
            order = torch.randperm(len(self.indices), generator=rng).tolist()
            indices = [self.indices[i] for i in order]
            batches = list(pack_batches(indices, self.lengths, self.budget))
            rng.manual_seed(self.seed + epoch + 9973)
            order = torch.randperm(len(batches), generator=rng).tolist()
            # Drop only the distributed tail to keep all ranks in lockstep.
            order = order[: len(order) // world * world]
            self.batches = [batches[i] for i in order[rank::world]]
        elif self.split == "val":
            indices = sorted(self.indices, key=lambda i: (self.lengths[i], i), reverse=True)
            long = [[i] for i in indices if self.lengths[i] > self.budget]
            short = [i for i in indices if self.lengths[i] <= self.budget]
            batches = long + list(pack_batches(short, self.lengths, self.budget))
            self.batches = batches[rank::world]
        else:
            self.batches = [[i] for i in self.indices[rank::world]]

    def __iter__(self):
        return iter(self.batches)

    def __len__(self):
        return len(self.batches)


def make_loaders(path: Path, split: str, max_frames: int | None, workers: int, seed: int):
    """Training pairs one batch per domain. Evaluation visits each eligible clip once."""
    dataset = LipDataset(path)

    def loader(indices, budget, domain=0):
        sampler = FrameBatches(indices, dataset.lengths, budget, split, seed + 1000 * domain)
        return DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=workers,
            collate_fn=collate,
            pin_memory=torch.cuda.is_available(),
        )

    if split in ("val", "test"):
        indices = [i for i, n in enumerate(dataset.lengths) if n > 0]
        if not indices:
            raise ValueError(f"No eligible {split} clips in {path}")
        # Validation uses a batch budget, never a clip-length cutoff.
        return loader(indices, 2400 if split == "val" else None)
    if split != "train":
        raise ValueError(f"Unknown split: {split}")

    domains = pickle.loads((dataset.path / "genre_id.pkl").read_bytes())
    indices = {0: [], 1: []}
    for i, (domain, length) in enumerate(zip(domains, dataset.lengths, strict=True)):
        if domain in indices and 0 < length <= 500:
            indices[domain].append(i)

    loaders = {d: loader(ids, max_frames // 2, d) for d, ids in indices.items()}
    if any(len(source) == 0 for source in loaders.values()):
        raise ValueError("Each source must supply at least one batch per rank")
    return loaders


def set_epoch(loader, epoch):
    """Reshuffle each source before calling zip(*loaders.values())."""
    sources = loader.values() if isinstance(loader, dict) else (loader,)
    for source in sources:
        source.batch_sampler.set_epoch(epoch)
