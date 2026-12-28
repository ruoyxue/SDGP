"""Train with PyTorch Lightning and evaluate the final checkpoint on ViSpeR-Wild."""

import argparse
import csv
from pathlib import Path

import pytorch_lightning as pl
import torch
import torch.distributed as dist
import yaml
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy, SingleDeviceStrategy
from pytorch_lightning.utilities.combined_loader import CombinedLoader

from datasets.loader import make_loaders, set_epoch, transform_video
from decoding.joint import recognize
from model.avhubert import AVHubert
from training.sdgp import episode, project_gradients
from tokenizer.vocab import Vocabulary


def learning_rate(epoch, config):
    warmup = config["warmup"]
    if epoch <= warmup:
        return config["lr"] * epoch / warmup
    progress = (epoch - warmup) / (config["epochs"] - warmup)
    return config["lr"] * config["final_lr_scale"] ** progress


def edit_distance(reference, hypothesis):
    row = list(range(len(hypothesis) + 1))
    for i, word in enumerate(reference, 1):
        prev, row = row, [i]
        for j, predicted in enumerate(hypothesis, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (word != predicted)))
    return row[-1]


class LipData(pl.LightningDataModule):
    def __init__(self, config, lang):
        super().__init__()
        self.cfg = config
        self.lang = lang

    def loader(self, name, split):
        path = Path(self.cfg["data_root"]) / name / self.lang / split
        budget = self.cfg["train_frames"] if split == "train" else None
        return make_loaders(path, split, budget, self.cfg["workers"], self.cfg["seed"])

    def train_dataloader(self):
        sources = self.loader("muavic-avspeech", "train")
        set_epoch(sources, self.trainer.current_epoch)
        return CombinedLoader(sources, mode="min_size")

    def val_dataloader(self):
        return self.loader("muavic", "val")

    def test_dataloader(self):
        return self.loader("ViSpeR-Wild", "test")


class SDGP(pl.LightningModule):
    def __init__(self, config, lang, training=True, pretrained=None):
        super().__init__()
        self.cfg = config
        self.lang = lang
        self.vocab = Vocabulary(lang)
        self.output = Path(config["output"]) / lang
        source = Path(config["data_root"]) / "muavic-avspeech" / lang
        self.model = AVHubert(len(self.vocab), pretrained, source if training else None)

    def configure_optimizers(self):
        cfg = self.cfg
        return torch.optim.AdamW(self.model.parameters(), lr=cfg["lr"], betas=cfg["betas"],
                                 eps=cfg["eps"], weight_decay=cfg["weight_decay"])

    def on_train_epoch_start(self):
        self.lr = learning_rate(self.current_epoch + 1, self.cfg)
        self.optimizers().param_groups[0]["lr"] = self.lr
        self.stats = torch.zeros(6, device=self.device, dtype=torch.float64)

    def prepare(self, batch, training=False):
        batch["video"] = transform_video(batch["video"], self.lang, training, self.cfg["mask_axis"])
        return batch

    def training_step(self, batch, batch_idx):
        if dist.is_available() and dist.is_initialized():
            seed = self.cfg["seed"] + 1000003 * self.global_step + 97 * dist.get_rank()
            rng = torch.Generator(device=self.device).manual_seed(seed)
            domain = torch.randint(2, (1,), generator=rng, device=self.device).item()
        else:
            domain = torch.randint(2, (1,)).item()
        source = self.prepare(batch[1 - domain], True)
        held_out = self.prepare(batch[domain], True)
        loss, test_loss, score, self.h = episode(
            self.model, source, held_out, domain, self.lr, self.cfg["clip"]
        )
        n = len(held_out["lengths"])
        self.stats[:3] += torch.stack((score * n, test_loss * n, score.new_tensor(n)))
        self.log("loss", loss, prog_bar=True, batch_size=n)
        return loss

    def on_before_optimizer_step(self, optimizer):
        self.stats[3:] += project_gradients(self.model, self.h, self.cfg["k"])
        self.h = None

    def configure_gradient_clipping(self, optimizer, gradient_clip_val, gradient_clip_algorithm):
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["clip"], error_if_nonfinite=True)

    def validation_step(self, batch, batch_idx):
        loss, _ = self.model(**self.prepare(batch))
        self.log("val_loss", loss, batch_size=len(batch["lengths"]), sync_dist=True, prog_bar=True)

    def on_train_epoch_end(self):
        totals = self.trainer.strategy.reduce(self.stats, reduce_op="mean")
        if not self.trainer.is_global_zero:
            return
        dep, loss, n, conflicts, cosine, valid = totals.tolist()
        metrics = dict(epoch=self.current_epoch + 1, lr=self.lr,
                       val_loss=self.trainer.callback_metrics["val_loss"].item(),
                       mean_dep_score=dep / n, mean_loss=loss / n,
                       mean_conflict_ratio=conflicts / self.trainer.num_training_batches,
                       mean_grad_cosine=cosine / valid if valid else float("nan"))
        path = self.output / "train_episode_stats.csv"
        with path.open("w" if self.current_epoch == 0 else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=metrics)
            if not f.tell():
                writer.writeheader()
            writer.writerow(metrics)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["lang"] = self.lang

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("lang", self.lang) != self.lang:
            raise ValueError("Checkpoint and tokenizer languages differ")

    def on_test_epoch_start(self):
        self.errors = self.words = 0
        self.predictions = []

    def test_step(self, batch, batch_idx):
        reference = self.vocab.decode(batch["labels"][0].tolist())
        tokens = recognize(self.model, self.prepare(batch), self.cfg["decode"])
        hypothesis = self.vocab.decode(tokens)
        self.predictions.append((reference, hypothesis))
        self.errors += edit_distance(reference.lower().split(), hypothesis.lower().split())
        self.words += len(reference.split())

    def on_test_epoch_end(self):
        if not self.words:
            raise ValueError("No reference words in test split")
        with (self.output / "predictions.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["reference", "hypothesis"])
            writer.writerows(self.predictions)
        result = f"WER: {100 * self.errors / self.words:.2f}% ({self.errors} errors, {self.words} words)"
        print(result)
        (self.output / "wer.txt").write_text(result + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=["es", "fr"], required=True)
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--checkpoint", type=Path, help="Resume training or test a checkpoint")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["k"] < 0:
        parser.error("SDGP requires a nonnegative margin k")

    pl.seed_everything(cfg["seed"], workers=True)
    data = LipData(cfg, args.lang)
    output = Path(cfg["output"]) / args.lang
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint
    gpus = torch.cuda.device_count()
    if args.mode == "train":
        module = SDGP(cfg, args.lang, pretrained=None if checkpoint else cfg["pretrained"])
        save = ModelCheckpoint(dirpath=output, save_last=True, save_top_k=0,
                               save_on_train_epoch_end=True, enable_version_counter=False)
        trainer = pl.Trainer(
            accelerator="gpu" if gpus else "cpu", devices=gpus or 1,
            strategy=DDPStrategy(find_unused_parameters=False, broadcast_buffers=False)
            if gpus > 1 else "auto",
            sync_batchnorm=gpus > 1, precision="bf16-mixed" if gpus else "32-true",
            max_epochs=cfg["epochs"], callbacks=[save], logger=False,
            use_distributed_sampler=False, reload_dataloaders_every_n_epochs=1,
            num_sanity_val_steps=0, gradient_clip_val=cfg["clip"],
        )
        trainer.fit(module, datamodule=data, ckpt_path=str(checkpoint) if checkpoint else None)
        if dist.is_initialized():
            dist.destroy_process_group()
        if not trainer.is_global_zero or trainer.interrupted:
            return
        checkpoint = output / "last.ckpt"

    checkpoint = checkpoint or output / "last.ckpt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"Testing {checkpoint} on ViSpeR-Wild")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    module = SDGP(cfg, args.lang, training=False)
    module.on_load_checkpoint(saved)
    if "state_dict" in saved:
        module.load_state_dict(saved["state_dict"])
    else:
        # Older releases stored the AV-HuBERT weights without a Lightning prefix.
        module.model.load_state_dict(saved["model"])
    del saved
    device = torch.device("cuda:0" if gpus else "cpu")
    tester = pl.Trainer(accelerator=device.type, devices=1, strategy=SingleDeviceStrategy(device),
                        logger=False, enable_checkpointing=False, use_distributed_sampler=False)
    tester.test(module, datamodule=data)


if __name__ == "__main__":
    main()
