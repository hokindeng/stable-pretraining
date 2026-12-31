"""Train and evaluate one method of the ImageNet-100 sweep.

    python train.py SimCLR --data /data/in100 --out /data/runs --accelerator neuron --devices 4

Writes ``<out>/<method>-s<seed>/``: ``curve.jsonl`` (accuracy every ``--eval-every``
epochs), ``last.ckpt`` and ``result.json`` at the end. Running the same command again resumes from ``last.ckpt``;
a finished run exits at once.
"""

import argparse
import json
import os
import time
from pathlib import Path

import lightning as pl
import numpy as np
import torch

import stable_pretraining as spt
from data import (
    TRAIN_TRANSFORMS,
    PixelDataset,
    eval_transform,
    per_class_indices,
    to_device,
)
from evaluate import extract, score
from fast import remove_waits, use_opencv, when_training_starts
from recipes import RECIPES

BASE_BATCH = 256


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("method", choices=sorted(RECIPES))
    p.add_argument("--data", required=True, help="folder written by data.py")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--batch-size", type=int, default=BASE_BATCH, help="global")
    p.add_argument("--warmup-epochs", type=float, default=10)
    p.add_argument("--lr", type=float, help="peak lr at batch 256")
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="", help="suffix of the run folder")
    p.add_argument("--accelerator", default="cpu", choices=["cpu", "gpu", "neuron"])
    p.add_argument("--devices", type=int, default=1)
    p.add_argument("--precision", default="bf16-mixed")
    p.add_argument("--workers", type=int, default=8, help="per device")
    p.add_argument("--eval-every", type=int, default=10, help="epochs")
    p.add_argument("--eval-per-class", type=int, default=100)
    p.add_argument("--final-per-class", type=int, help="default: all images")
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--checkpoint-every", type=int, default=5, help="epochs")
    p.add_argument("--stage1", help="run folder of the method this one starts from")
    p.add_argument("--max-steps", type=int, default=-1, help="stop early (tests)")
    p.add_argument("--steps-per-epoch", type=int, help="shorten epochs (tests)")
    p.add_argument("--synthetic", action="store_true", help="repeat one batch")
    return p.parse_args(argv)


def build(args, steps, dataset_size):
    """Instantiate the method with its recipe, its backbone and its optimizer."""
    recipe = RECIPES[args.method]
    cls = getattr(spt.methods, args.method)
    kwargs = dict(recipe.kwargs)
    if recipe.encoder_arg:
        kwargs[recipe.encoder_arg] = recipe.backbone
    if args.method == "DIET":
        kwargs["num_samples"] = dataset_size
    if args.method in ("PIRL", "CMC"):
        kwargs["memory_size"] = dataset_size
    if args.method == "PCL":  # the class default of 2 negatives is a toy value
        kwargs["num_proto_negatives"] = min(1024, pcl_clusters(dataset_size)[0] // 2)
    if args.method == "CAPI":
        kwargs.update(total_steps=steps, warmup_steps=max(1, steps // 10))
    if recipe.needs:
        encoder = load_stage1(args, recipe)
        if args.method == "SALT":
            kwargs["teacher_state_dict"] = encoder.state_dict()
        else:
            kwargs["pretrained_encoder"] = encoder.vit
    module = cls(**kwargs)
    if not recipe.own_optim:
        scale = args.batch_size / BASE_BATCH
        warmup = max(1, round(args.warmup_epochs / args.epochs * steps))
        module.optim = {
            "optimizer": {
                "type": "AdamW",
                "lr": (args.lr or recipe.lr) * scale,
                "weight_decay": recipe.weight_decay
                if args.weight_decay is None
                else args.weight_decay,
                "betas": recipe.betas,
                "fused": True,  # one operation instead of several per parameter list
            },
            "scheduler": {
                "type": "LinearWarmupCosineAnnealing",
                "total_steps": max(steps, warmup + 1),
                "peak_step": warmup,
            },
            "interval": "step",
        }
    return module


def load_stage1(args, recipe):
    """Encoder of the finished ``needs`` run, for the two second-stage methods."""
    if not args.stage1:
        raise SystemExit(
            f"{args.method} needs --stage1 <folder of the {recipe.needs} run>"
        )
    folder = Path(args.stage1)
    if not (folder / "result.json").exists():
        raise SystemExit(f"{folder} is not finished")
    first = RECIPES[recipe.needs]
    model = getattr(spt.methods, recipe.needs)(
        **first.kwargs, **{first.encoder_arg: first.backbone}
    )
    state = torch.load(folder / "last.ckpt", map_location="cpu", weights_only=False)
    model.load_state_dict(
        {k: v for k, v in state["state_dict"].items() if k in model.state_dict()}
    )
    return model.encoder


def pcl_clusters(images):
    """The paper's 25k, 50k and 100k clusters for 1.28M images, scaled down."""
    return [max(32, int(images * k / 1_281_167)) for k in (25e3, 50e3, 100e3)]


def pcl_collate(samples):
    """PCL reads the views and the dataset ``indices`` as top-level tensors."""
    batch = torch.utils.data.default_collate(samples)
    if "view1" not in batch:  # clean images, for the clustering
        return {"image": batch["image"], "indices": batch["sample_idx"]}
    view1, view2 = batch["view1"], batch["view2"]
    return {
        "view1": view1["image"],
        "view2": view2["image"],
        "indices": view1["sample_idx"],
        "label": view1["label"],
    }


#: Speed counts from here: past the shapes that a filling queue goes through.
WARM = 70


class Curve(pl.Callback):
    """Evaluate with :mod:`evaluate` during training and log speed."""

    def __init__(self, args, folder, layout):
        self.args, self.folder, self.layout = args, folder, layout
        self.loaders = None
        self.start = self.steps = 0
        self.losses = []

    def _loader(self, split, indices=None):
        return torch.utils.data.DataLoader(
            PixelDataset(self.args.data, split, eval_transform(self.layout), indices),
            batch_size=self.args.eval_batch,
            num_workers=self.args.workers,
        )

    def evaluate(self, trainer, module, full=False):
        labels = PixelDataset(self.args.data, "train").labels
        count = self.args.final_per_class if full else self.args.eval_per_class
        train = self._loader("train", per_class_indices(labels, 0, count))
        autocast = trainer.precision_plugin.forward_context
        device = module.device
        features = [
            extract(module, loader, device, autocast)
            for loader in (train, self._loader("validation"))
        ]
        return score(*features, tune=full)

    def on_train_start(self, trainer, module):
        when_training_starts(module, trainer)

    def on_train_epoch_start(self, trainer, module):
        self.start, self.steps, self.losses = time.time(), 0, []

    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        self.steps += 1
        if (
            self.steps % 50 == 0 or self.steps <= 3 or self.steps == WARM
        ):  # reading the loss syncs the device
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs
            self.losses.append(float(loss.detach()))
            if not np.isfinite(self.losses[-1]):
                raise FloatingPointError(f"loss is {self.losses[-1]}")
        # Time from step WARM, right after a sync, when the run is long enough. The first
        # steps compile, and queued work would otherwise count as done.
        if self.steps in (5, WARM):
            self.warm, self.warm_steps = time.time(), self.steps

    def on_train_epoch_end(self, trainer, module):
        if not trainer.is_global_zero:
            self._others_wait(trainer)
            return
        epoch = trainer.current_epoch + 1
        now = time.time()
        row = {
            "epoch": epoch,
            "step": trainer.global_step,
            "loss": self.losses[-1] if self.losses else None,
            "seconds": round(now - self.start, 1),
        }
        if self.steps > 10 and self.steps != WARM:
            row["images_per_second"] = round(
                (self.steps - self.warm_steps)
                * self.args.batch_size
                / (now - self.warm),
                1,
            )
        last = epoch == trainer.max_epochs
        if epoch % self.args.eval_every == 0 and not last:
            row.update(self.evaluate(trainer, module))
            row["eval_seconds"] = round(time.time() - now, 1)
        with open(self.folder / "curve.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        self._others_wait(trainer)

    @staticmethod
    def _others_wait(trainer):
        if trainer.world_size > 1:
            trainer.strategy.barrier("curve")


class SaveLast(pl.Callback):
    """Write ``last.ckpt`` in the run folder at epoch boundaries.

    ``Manager`` redirects every ``ModelCheckpoint`` to its own cache folder; the sweep
    needs a fixed place to resume from, on this machine or on the next one.
    """

    def __init__(self, path, every):
        self.path, self.every = path, every

    def on_train_epoch_end(self, trainer, module):
        epoch = trainer.current_epoch + 1
        if epoch % self.every == 0 or epoch == trainer.max_epochs:
            trainer.save_checkpoint(self.path)


def make_trainer(args, folder, callbacks, steps_per_epoch):
    config = dict(
        _target_="lightning.pytorch.Trainer",
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        max_epochs=args.epochs,
        max_steps=args.max_steps,
        limit_train_batches=steps_per_epoch,
        limit_val_batches=0,
        num_sanity_val_steps=0,
        enable_checkpointing=False,  # SaveLast does it
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(folder),
    )
    if RECIPES[args.method].unused_parameters and args.devices > 1:
        config["strategy"] = "ddp_find_unused_parameters_true"
    if args.accelerator == "neuron":
        from stable_pretraining.utils.neuron import resolve_neuron_trainer_config

        resolve_neuron_trainer_config(config)
    import hydra

    return hydra.utils.instantiate(config, _convert_="object", _partial_=True)(
        callbacks=callbacks
    )


class Synthetic(torch.utils.data.Dataset):
    """One augmented sample repeated, to time the device without the data pipeline."""

    def __init__(self, dataset):
        self.samples, self.length = [dataset[i] for i in range(64)], len(dataset)

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        return self.samples[i % 64]


def main(argv=None):
    args = parse_args(argv)
    recipe = RECIPES[args.method]
    folder = Path(args.out).resolve() / f"{args.method}-s{args.seed}{args.tag}"
    folder.mkdir(parents=True, exist_ok=True)
    result = folder / "result.json"
    if result.exists():
        print(f"{result} exists, nothing to do")
        return
    pl.seed_everything(args.seed, workers=True)
    spt.set(
        cache_dir=str(folder / "spt"),
        requeue_checkpoint=False,  # SaveLast does it
        default_callbacks={"hf_checkpoint": False, "env_dump": False},
    )

    use_opencv()
    transform = TRAIN_TRANSFORMS[recipe.views][0]()
    dataset = PixelDataset(args.data, "train", transform)
    if args.synthetic:
        dataset = Synthetic(dataset)
    collate = pcl_collate if args.method == "PCL" else None
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size // args.devices,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        collate_fn=collate,
    )
    steps_per_epoch = len(dataset) // args.batch_size
    if args.steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.steps_per_epoch)
    steps = steps_per_epoch * args.epochs
    module = build(args, steps, len(dataset))

    curve = Curve(args, folder, recipe.views)
    callbacks = [curve, SaveLast(folder / "last.ckpt", args.checkpoint_every)]
    if args.method == "PCL":
        from stable_pretraining.methods.pcl import PCLClusteringCallback

        clustering = torch.utils.data.DataLoader(
            PixelDataset(args.data, "train", eval_transform(normalize=True)),
            batch_size=args.eval_batch,
            num_workers=args.workers,
            collate_fn=pcl_collate,
        )
        callbacks.append(
            PCLClusteringCallback(
                clustering, pcl_clusters(len(dataset)), refresh_every=5
            )
        )

    trainer = make_trainer(args, folder, callbacks, steps_per_epoch)
    last = folder / "last.ckpt"
    manager = spt.Manager(
        trainer=trainer,
        module=module,
        data=spt.data.DataModule(train=loader),
        seed=args.seed,
        ckpt_path=str(last) if last.exists() else None,
        weights_only=False,
        compile=False,
    )
    module.transfer_batch_to_device = lambda batch, device, _: to_device(batch, device)
    remove_waits(module, trainer)
    start = time.time()
    manager()
    if trainer.interrupted or trainer.current_epoch < args.epochs:
        print("stopped before the last epoch", flush=True)
        return
    if trainer.is_global_zero:
        device = trainer.strategy.root_device
        final = curve.evaluate(trainer, module.to(device), full=True)
        meta = type(module).meta
        final.update(
            method=args.method,
            name=meta.name,
            family=meta.family,
            paper=meta.citation.short if meta.citation else None,
            url=meta.citation.url if meta.citation else None,
            note=recipe.note,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=None if recipe.own_optim else args.lr or recipe.lr,
            seed=args.seed,
            last_session_seconds=round(time.time() - start),
            spt=spt.__version__,
        )
        tmp = result.with_suffix(".tmp")
        tmp.write_text(json.dumps(final, indent=1))
        tmp.rename(result)
        print(json.dumps(final), flush=True)
    else:
        # Rank 0 may use the compile service of this process while it evaluates.
        parent = os.getppid()
        while not result.exists() and os.getppid() == parent:
            time.sleep(1)


if __name__ == "__main__":
    main()
