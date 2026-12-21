"""Fit Phase 2 on train/validation wells and evaluate frozen artifacts on 16B."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from repro import DATA, FEATURES, RESULTS, SEEDS, SPLIT, load, signed_gradient, split_audit, write_json

WINDOW = 128
PATCH = 8
BATCH = 256
CANDIDATES = ("Smooth-DCDNN", "CatBoost", "PhysDrill-Transformer", "Sequence-only", "Matched-MLP")
PENALTIES = (0.05, 0.05, 0.02)
CONTEXT_COLUMNS = (3, 4)


class PatchEncoder(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.embed = nn.Linear(len(FEATURES) * 2 + 1, width)
        self.convs = nn.ModuleList([nn.Conv1d(width, width, k, padding=k // 2) for k in (3, 7)])
        self.mix = nn.Linear(2 * width, width)
        self.position = nn.Parameter(torch.zeros(WINDOW // PATCH, width))
        self.encoder = nn.TransformerEncoderLayer(width, 4, dim_feedforward=64, dropout=0,
                                                   activation="gelu", batch_first=True, norm_first=True)
        self.summary = nn.LayerNorm(width)

    def forward(self, history, present):
        batch = len(history)
        patches = history.reshape(batch, WINDOW // PATCH, PATCH, len(FEATURES))
        valid = present.reshape(batch, WINDOW // PATCH, PATCH, 1)
        counts = valid.sum(2)
        averages = (patches * valid).sum(2) / counts.clamp_min(1)
        encoded = self.embed(torch.cat((averages, patches[:, :, -1], counts / PATCH), dim=-1))
        encoded = encoded * counts.gt(0)
        channels = encoded.transpose(1, 2)
        convolution = self.mix(torch.cat([F.gelu(layer(channels)) for layer in self.convs], 1).transpose(1, 2))
        tokens = encoded + convolution + self.position
        # The current row is never in history. Empty patches are masked,
        # leaving one learned context token for the first row of a segment.
        padding = counts.squeeze(-1).eq(0)
        padding[:, -1] = False
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        return self.summary(encoded[:, -1])


class Regressor(nn.Module):
    def __init__(self, sequential, constrained, mean, std):
        super().__init__()
        self.context_encoder = PatchEncoder() if sequential else None
        self.constrained = constrained
        context_width = len(CONTEXT_COLUMNS) + (32 if sequential else 0)
        widths = [len(FEATURES) + context_width - len(CONTEXT_COLUMNS), 128, 128, 128, 96, 96, 96, 1]
        layers = []
        for i, (left, right) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(left, right))
            if i < len(widths) - 2:
                layers.append(nn.GELU())
        self.head = nn.Sequential(*layers)
        if constrained:
            self.thresholds = nn.Sequential(nn.Linear(context_width, 16), nn.GELU(), nn.Linear(16, 2))
            self.register_buffer("control_mean", torch.as_tensor(mean[:2]))
            self.register_buffer("control_std", torch.as_tensor(std[:2]))

    def encode(self, h, available):
        return self.context_encoder(h, available) if self.context_encoder is not None else None

    def predict(self, x, past):
        context = x[:, CONTEXT_COLUMNS]
        inputs = x
        if past is not None:
            context = torch.cat((context, past), dim=1)
            inputs = torch.cat((x, past), dim=1)
        raw = self.head(inputs).squeeze(1)
        if not self.constrained:
            return raw
        thresholds = 0.2 * self.control_mean * self.thresholds(context).sigmoid()
        control_gap = x[:, :2] + (self.control_mean - thresholds) / self.control_std
        return F.softplus(raw) * torch.sigmoid(control_gap / 0.3).prod(dim=1)


def rows(split, mean=None, std=None, scale=None, *, allow_test=False):
    frame = load(split, allow_test=allow_test).sort_values(
        ["well", "bit_run_start_ft", "depth_bin"], ignore_index=True)
    features = frame[FEATURES].to_numpy(dtype=np.float32)
    target = frame.rop_mph.to_numpy(dtype=np.float32)
    if mean is None:
        mean, std = features.mean(0), features.std(0)
        scale = float(np.sqrt(np.mean(target ** 2)))
    indices = np.arange(len(frame))
    # The window stops at well/run boundaries, or a gap greater than 2 m.
    delta = frame.depth_bin.diff()
    reset = (frame.well.ne(frame.well.shift()) |
             frame.bit_run_start_ft.ne(frame.bit_run_start_ft.shift()) | delta.gt(8))
    starts = np.maximum.accumulate(np.where(reset, indices, 0))
    history = indices[:, None] + np.arange(-WINDOW, 0)[None, :]
    valid = history >= starts[:, None]
    history = np.maximum(history, 0)
    return ((features - mean) / std, target / scale, history, valid,
            np.minimum(indices - starts, WINDOW)), (mean, std, scale)


def tensor_rows(arrays, device):
    return tuple(torch.as_tensor(array if array.flags.writeable else array.copy(), device=device)
                 for array in arrays[:4])


def predictions(model, data, indices):
    x, _, history, mask = data
    h = history[indices]
    v = mask[indices]
    return model.predict(x[indices], model.encode(x[h] * v.unsqueeze(-1), v))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def build(name, normalization):
    mean, std, _ = normalization
    return Regressor(name in ("PhysDrill-Transformer", "Sequence-only"),
                     name in ("PhysDrill-Transformer", "Smooth-DCDNN"), mean, std)


def train_torch(name, seed, train, val, normalization, epochs, path):
    seed_all(seed)
    model = build(name, normalization).cuda()
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.ndim > 1 else no_decay).append(p)
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 1e-3},
                                   {"params": no_decay, "weight_decay": 0}], lr=1e-3, fused=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=5e-5)
    x, y, history, mask = train
    order_rng = torch.Generator().manual_seed(seed)
    penalties = x.new_tensor(PENALTIES)
    best, best_epoch = float("inf"), None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x), generator=order_rng).split(BATCH):
            idx = idx.cuda()
            x_current = x[idx].detach().requires_grad_(model.constrained)
            if model.context_encoder is None:
                encoding = None
            else:
                past_valid = mask[idx]
                encoding = model.encode(x[history[idx]] * past_valid.unsqueeze(-1), past_valid)
            pred = model.predict(x_current, encoding)
            loss = F.huber_loss(pred, y[idx], delta=0.5)
            if model.constrained:
                slopes = signed_gradient(pred, x_current, create_graph=True)
                loss = loss + (F.relu(-slopes).mean(0) * penalties).sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            prediction = torch.cat([predictions(model, val, idx) for idx in
                                    torch.arange(len(val[0]), device="cuda").split(512)])
            mse = float((prediction - val[1]).square().mean())
        if mse < best:
            best, best_epoch = mse, epoch + 1
            torch.save({key: value.cpu() for key, value in model.state_dict().items()}, path)
    return best_epoch, best ** .5 * normalization[2]


def tree_features(data):
    return data[0], data[1]


def train_tree(seed, train, val, normalization, path):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(iterations=800, depth=6, learning_rate=0.05,
                              random_seed=seed, thread_count=2, allow_writing_files=False, verbose=False)
    x, y = tree_features(train)
    model.fit(x, y, eval_set=tree_features(val), use_best_model=True, early_stopping_rounds=70)
    model.save_model(str(path))
    return model.get_best_iteration() + 1, model.get_best_score()["validation"]["RMSE"] * normalization[2]


def train(output, epochs):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"split": split_audit(), "features": FEATURES, "seeds": SEEDS, "epochs": epochs,
                "window_bins": WINDOW, "patch_bins": PATCH, "penalties": PENALTIES, "runs": []}
    train_data, normalization = rows("train")
    val_data, _ = rows("validation", *normalization)
    mean, std, scale = normalization
    manifest["normalization"] = [mean.tolist(), std.tolist(), scale]
    manifest["history_support"] = {
        split: np.quantile(data[-1], [0, .25, .5, .75, 1]).tolist()
        for split, data in (("train", train_data), ("validation", val_data))
    }
    manifest["dev_data_sha256"] = {well: sha(DATA / f"{well}.parquet")
                                    for split in ("train", "validation") for well in SPLIT[split]}
    for seed in SEEDS:
        for name in CANDIDATES:
            path = output / f"{name}-{seed}.model"
            started = time.perf_counter()
            if name == "CatBoost":
                epoch, metric = train_tree(seed, train_data, val_data, normalization, path)
            else:
                epoch, metric = train_torch(name, seed, tensor_rows(train_data, "cuda"),
                                            tensor_rows(val_data, "cuda"), normalization, epochs, path)
            run = {"model": name, "seed": seed, "best_epoch": epoch, "validation_rmse_mph": metric,
                   "wall_s": time.perf_counter() - started, "file": path.name, "sha256": sha(path)}
            manifest["runs"].append(run)
            print(run, flush=True)
    manifest["torch"] = torch.__version__
    manifest["gpu"] = torch.cuda.get_device_name()
    write_json(output / "manifest.json", manifest)


def metric(pred, y, slopes):
    diff = pred - y
    violation = slopes < -1e-6
    return {"mae_mph": float(np.abs(diff).mean()), "rmse_mph": float(np.sqrt(np.mean(diff ** 2))),
            "mre_pct": float(100 * np.mean(np.abs(diff) / y)),
            "r2": float(1 - (diff ** 2).sum() / ((y - y.mean()) ** 2).sum()),
            "negative_rop_pct": float(100 * np.mean(pred < 0)),
            "positive_rop_pct": float(100 * np.mean(pred > 0)),
            "monotonic_any_pct": float(100 * violation.any(axis=1).mean()),
            "monotonic_wob_pct": float(100 * violation[:, 0].mean()),
            "monotonic_rpm_pct": float(100 * violation[:, 1].mean()),
            "monotonic_footage_pct": float(100 * violation[:, 2].mean()),
            "mean_prediction_mph": float(pred.mean())}


def predict_torch(name, state, normalization, data):
    model = build(name, normalization)
    model.load_state_dict(state)
    model.eval()
    predictions_out, slopes = [], []
    x, _, history, mask = tensor_rows(data, "cpu")
    _, std, scale = normalization
    for idx in torch.arange(len(x)).split(512):
        v = mask[idx]
        with torch.no_grad():
            context = model.encode(x[history[idx]] * v.unsqueeze(-1), v)
        row = x[idx].requires_grad_()
        pred = model.predict(row, context)
        grad = signed_gradient(pred, row)
        predictions_out.append(pred.detach().numpy() * scale)
        slopes.append(grad.detach().numpy() * scale / std[:3])
    return np.concatenate(predictions_out), np.concatenate(slopes)


def predict_tree(path, data, normalization):
    from catboost import CatBoostRegressor

    model = CatBoostRegressor(thread_count=2).load_model(str(path))
    x, _ = tree_features(data)
    _, std, scale = normalization
    prediction = model.predict(x, thread_count=2) * scale
    slopes = []
    for col, step, sign in ((0, 1., 1), (1, 1., 1), (2, .25, -1)):
        plus = x.copy()
        plus[:, col] += step / std[col]
        slopes.append(sign * (model.predict(plus, thread_count=2) * scale - prediction) / step)
    return prediction, np.stack(slopes, axis=1)


def evaluate(output):
    seed_all(17)
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest["split"] != split_audit() or manifest["features"] != FEATURES:
        raise ValueError("Split or features changed")
    expected = {(name, seed) for name in CANDIDATES for seed in SEEDS}
    runs = manifest["runs"]
    if len(runs) != len(expected) or {(run["model"], run["seed"]) for run in runs} != expected:
        raise ValueError("Complete and freeze all model/seed pairs before opening blind data")
    for well, digest in manifest["dev_data_sha256"].items():
        if sha(DATA / f"{well}.parquet") != digest:
            raise ValueError(f"Development well changed: {well}")
    for run in runs:
        if sha(output / run["file"]) != run["sha256"]:
            raise ValueError("Checkpoint changed since freeze")
    mean, std, scale = manifest["normalization"]
    normalization = np.array(mean, dtype=np.float32), np.array(std, dtype=np.float32), scale
    data, _ = rows("blind", *normalization, allow_test=True)
    manifest["blind_data_sha256"] = {well: sha(DATA / f"{well}.parquet") for well in SPLIT["blind"]}
    manifest["history_support"]["blind"] = np.quantile(data[-1], [0, .25, .5, .75, 1]).tolist()
    truth = data[1].astype(np.float64) * scale
    for run in manifest["runs"]:
        path = output / run["file"]
        if run["model"] == "CatBoost":
            pred, slopes = predict_tree(path, data, normalization)
        else:
            pred, slopes = predict_torch(run["model"], torch.load(path, weights_only=True), normalization, data)
        run["metrics"] = metric(pred.astype(np.float64), truth, slopes)
        run["predictions_sha256"] = hashlib.sha256(pred.tobytes()).hexdigest()
    write_json(output / "blind.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "unblind"))
    parser.add_argument("--output", type=Path, default=RESULTS / "phase2")
    parser.add_argument("--epochs", type=int, default=24)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.output, args.epochs)
    else:
        evaluate(args.output)
