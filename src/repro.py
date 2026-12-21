"""Train on fixed whole wells, select checkpoints on validation and explicitly unblind."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time

from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from prepare import DATA, ROOT

RESULTS = ROOT / "results"
SPLIT = {"train": ["16A", "56"], "validation": ["78B"], "blind": ["16B"]}
FEATURES = ["wob_kn", "rpm", "footage_m", "depth_m", "bit_diameter_m",
            "torque_knm", "flow_lpm", "spp_mpa"]
SEEDS = (17, 41, 73)
THRESHOLDS = (0.0, 0.0)
WEIGHTS = (0.27, 0.12, 0.01)


class Model(LightningModule):
    def __init__(self, constrained, mean, std):
        super().__init__()
        self.save_hyperparameters()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std))
        self.register_buffer("thresholds", torch.tensor(THRESHOLDS))
        self.register_buffer("penalty_weights", torch.tensor(WEIGHTS))
        widths = [len(FEATURES), 128, 128, 128, 96, 96, 96]
        self.layers = nn.Sequential(*[
            layer for left, right in zip(widths, widths[1:])
            for layer in (nn.Linear(left, right), nn.ReLU())
        ], nn.Linear(widths[-1], 1))
        if constrained:
            nn.init.constant_(self.layers[-1].bias, 0.5)

    def forward(self, x):
        raw = self.layers(x).squeeze(-1)
        if self.hparams.constrained:
            offset = x[:, :2] + (self.mean[:2] - self.thresholds) / self.std[:2]
            gated = F.relu(offset).prod(dim=1) * raw
            return F.relu(gated).square()
        return raw

    def training_step(self, batch):
        x, y = batch
        x = x.requires_grad_(self.hparams.constrained)
        pred = self(x)
        loss = F.mse_loss(pred, y)
        if self.hparams.constrained:
            grad = signed_gradient(pred, x, create_graph=True)
            loss = loss + (F.relu(-grad).mean(dim=0) * self.penalty_weights).sum()
        return loss

    def validation_step(self, batch):
        x, y = batch
        self.log("val_mse", F.mse_loss(self(x), y), on_epoch=True, batch_size=len(y))

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=0.001)


def signed_gradient(pred, x, create_graph=False):
    grad = torch.autograd.grad(pred.sum(), x, create_graph=create_graph)[0]
    return grad[:, :3] * grad.new_tensor([1, 1, -1])


def load(split, *, allow_test=False):
    if split == "blind" and not allow_test:
        raise PermissionError("Explicit unblinding required")
    frames = []
    for well in SPLIT[split]:
        frame = pd.read_parquet(DATA / f"{well}.parquet")
        if set(frame.well) != {well} or frame.duplicated(["bit_run_start_ft", "depth_bin"]).any():
            raise ValueError(f"Corrupt split inputs for {well}")
        frame = frame.dropna(subset=FEATURES + ["rop_mph"])
        if frame.empty:
            raise ValueError(f"No complete model observations for {well}")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def dataset(frame, mean, std, y_scale):
    x = frame[FEATURES].to_numpy(dtype=np.float32)
    y = frame.rop_mph.to_numpy(dtype=np.float32)
    return TensorDataset(torch.from_numpy((x - mean) / std), torch.from_numpy(y / y_scale))


def configure_runtime():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")


def split_audit():
    ids = [well for wells in SPLIT.values() for well in wells]
    if len(set(ids)) != len(ids):
        raise ValueError("Well overlap")
    return {"wells": SPLIT, "overlap_count": 0}


def train(args):
    configure_runtime()
    audit = split_audit()
    train_frame, val_frame = load("train"), load("validation")
    x = train_frame[FEATURES].to_numpy(dtype=np.float32)
    mean, std = x.mean(0), x.std(0)
    if np.any(std <= 0):
        raise ValueError("Constant training feature")
    y_scale = float(np.sqrt(np.mean(train_frame.rop_mph ** 2)))
    train_set = dataset(train_frame, mean, std, y_scale)
    val_loader = DataLoader(dataset(val_frame, mean, std, y_scale), batch_size=2048)
    manifest = {
        "split": audit, "features": FEATURES, "seeds": SEEDS, "epochs": args.epochs,
        "batch_size": 1024, "thresholds_kn_rpm": THRESHOLDS, "penalty_weights": WEIGHTS,
        "feature_mean": mean.tolist(), "feature_std": std.tolist(), "target_scale_mph": y_scale,
        "rows_by_split": {"train": len(train_frame), "validation": len(val_frame)},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "lightning": __import__("lightning").__version__, "accelerator": args.accelerator},
        "train_data_sha256": {well: sha(DATA / f"{well}.parquet") for well in SPLIT["train"]},
        "validation_data_sha256": {well: sha(DATA / f"{well}.parquet") for well in SPLIT["validation"]},
        "runs": [],
    }
    for seed in SEEDS:
        for name in ("DNN", "DCDNN"):
            seed_everything(seed, workers=True)
            torch.use_deterministic_algorithms(True)
            train_loader = DataLoader(train_set, batch_size=1024, shuffle=True,
                                      generator=torch.Generator().manual_seed(seed))
            model = Model(name == "DCDNN", mean.tolist(), std.tolist())
            # Pair all weights and biases across models. A positive raw DCDNN
            # intercept keeps the initial squared ReLU gate in its active region.
            if name == "DNN":
                nn.init.constant_(model.layers[-1].bias, 0.5)
            check = ModelCheckpoint(dirpath=RESULTS, filename=f"{name}_{seed}",
                                    auto_insert_metric_name=False, enable_version_counter=False,
                                    monitor="val_mse", mode="min", save_top_k=1)
            trainer = Trainer(max_epochs=args.epochs, accelerator=args.accelerator,
                              devices=1, deterministic=True, callbacks=[check],
                              logger=False, enable_progress_bar=False, enable_model_summary=False,
                              num_sanity_val_steps=0)
            start = time.perf_counter()
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
            elapsed = time.perf_counter() - start
            path = Path(check.best_model_path)
            manifest["runs"].append({
                "model": name, "seed": seed, "training_s": elapsed, "file": path.name,
                "sha256": sha(path), "best_val_rmse_mph": float(check.best_model_score.sqrt()) * y_scale,
            })
            print(f"{name} {seed}: {elapsed:.2f}s", flush=True)
    write_json(RESULTS / "training_manifest.json", manifest)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def measure(model, x, y, scale):
    start = time.perf_counter()
    pred, signs, boundary = [], [], []
    for batch in x.split(2048):
        batch = batch.detach().requires_grad_()
        prediction = model(batch)
        grad = signed_gradient(prediction, batch).detach()
        signs.append(grad * scale / model.std[:3])
        pred.append(prediction.detach() * scale)
        # Test equality and below-threshold WOB/RPM independently. Keep the
        # other control strictly active so a second gate cannot mask failure.
        with torch.no_grad():
            for control in (0, 1):
                other = 1 - control
                probe = batch.detach().clone()
                probe[:, other] = torch.maximum(
                    probe[:, other], (model.thresholds[other] - model.mean[other] + 1)
                    / model.std[other])
                for delta in (0, -1):
                    probe[:, control] = (model.thresholds[control] + delta
                                         - model.mean[control]) / model.std[control]
                    boundary.append(model(probe).abs() * scale > 1e-6)
    pred = torch.cat(pred).double()
    grad = torch.cat(signs)
    truth = y.double() * scale
    error = pred - truth
    violations = grad < -1e-6
    metrics = {
        "mre_pct": float((error.abs() / truth).mean() * 100),
        "mae_mph": float(error.abs().mean()),
        "rmse_mph": float(error.square().mean().sqrt()),
        "r2": float(1 - error.square().sum() / (truth - truth.mean()).square().sum()),
        "negative_rop_pct": float((pred < 0).double().mean() * 100),
        "monotonic_any_pct": float(violations.any(dim=1).double().mean() * 100),
        "monotonic_wob_pct": float(violations[:, 0].double().mean() * 100),
        "monotonic_rpm_pct": float(violations[:, 1].double().mean() * 100),
        "monotonic_footage_pct": float(violations[:, 2].double().mean() * 100),
        "boundary_probe_violation_pct": float(torch.cat(boundary).double().mean() * 100),
        "evaluation_s": time.perf_counter() - start,
    }
    return metrics


def evaluate():
    configure_runtime()
    audit = split_audit()
    manifest = json.loads((RESULTS / "training_manifest.json").read_text())
    if manifest["split"] != audit or manifest["features"] != FEATURES:
        raise ValueError("Frozen run configuration mismatch")
    for run in manifest["runs"]:
        if sha(RESULTS / run["file"]) != run["sha256"]:
            raise ValueError("Frozen checkpoint checksum mismatch")
    frame = load("blind", allow_test=True)
    mean, std = (np.asarray(manifest[f"feature_{key}"], dtype=np.float32) for key in ("mean", "std"))
    scale = manifest["target_scale_mph"]
    for run in manifest["runs"]:
        model = Model.load_from_checkpoint(RESULTS / run["file"], map_location="cpu").eval()
        x, y = dataset(frame, mean, std, scale).tensors
        run["metrics"] = measure(model, x, y, scale)
        run["wall_s"] = run["training_s"] + run["metrics"]["evaluation_s"]
    manifest["rows_by_split"]["blind"] = len(frame)
    manifest["blind_data_sha256"] = {well: sha(DATA / f"{well}.parquet") for well in SPLIT["blind"]}
    write_json(RESULTS / "phase1_dcdnn_repro.json", manifest)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["train", "unblind"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--accelerator", choices=["cpu", "gpu"], default="cpu")
    options = parser.parse_args()
    if options.stage == "train":
        train(options)
    else:
        evaluate()
