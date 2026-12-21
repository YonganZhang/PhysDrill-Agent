"""Offline FORGE 16B action replay with three agents and frozen Phase 2 models."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase2 import WINDOW, build, seed_all, sha
from repro import DATA, FEATURES, RESULTS, SEEDS, load, split_audit, write_json

WOB, RPM, FOOTAGE, DEPTH, DIAMETER, TORQUE, FLOW, SPP = range(len(FEATURES))
POLICIES = ("guarded", "static_grid", "sequence_unconstrained")
METRICS = ("rop_mph", "bmse_mpa", "bmse_per_rop")
POLICY_SPECS = {
    "grid_points_per_control": 9, "uncertainty_multiplier": 1.0,
    "global_training_quantiles": [0.01, 0.99], "history_max_bins": WINDOW,
    "wear_footage_train_quantile": 0.9, "hardness_lookback_bins": [16, 64],
    "wob_rpm_base_max_ramp": [35.0, 12.0],
    "static_box_kn_rpm": [[0.0, 160.0], [0.0, 100.0]],
}


def energy(actions, torque, rop, diameter):
    area = np.pi * diameter ** 2 / 4
    with np.errstate(divide="ignore", invalid="ignore"):
        bmse = (actions[:, WOB] + 120 * np.pi * actions[:, RPM] * torque / rop) / (1000 * area)
        valid = (rop > 0) & (actions >= 0).all(1) & (torque > 0) & np.isfinite(bmse)
        return np.where(valid, bmse, np.nan)


@dataclass(frozen=True)
class State:
    regime: str
    hardness_shift: float
    wear: float
    lo: np.ndarray
    hi: np.ndarray
    ramp: np.ndarray


class PerceptionAgent:
    def __init__(self, training):
        self.bounds = training[["wob_kn", "rpm", "torque_knm", "flow_lpm", "spp_mpa"]].quantile(
            POLICY_SPECS["global_training_quantiles"]).to_numpy()
        self.wear_scale = float(training.footage_m.quantile(POLICY_SPECS["wear_footage_train_quantile"]))

    def estimate(self, row, earlier):
        # A lagged torque/load proxy responds to changing formation and friction.
        # It is not a lithology measurement or observed wear grade.
        ratio = np.log(np.maximum(earlier[:, TORQUE], .01) / np.maximum(earlier[:, WOB], .1))
        previous = ratio[-64:-16]
        shift = float(np.median(ratio[-16:]) - np.median(previous)) if len(previous) else 0.0
        regime = "hardening" if shift > .2 else "softening" if shift < -.2 else "stable"
        wear = float(np.clip(row[FOOTAGE] / self.wear_scale, 0, 1))
        center = row[:2]
        span = np.array([.24, .25]) * (1 - .30 * wear) * (.8 if regime == "hardening" else 1)
        lo = np.maximum(self.bounds[0, :2], center * (1 - span))
        hi = np.minimum(self.bounds[1, :2], center * (1 + span))
        ramp = np.array(POLICY_SPECS["wob_rpm_base_max_ramp"]) * (1 - .30 * wear)
        return State(regime, shift, wear, lo, hi, ramp)


class PredictionAgent:
    def __init__(self, normalization, training):
        # The fold loader already verified the selected model files.
        self.normalization = normalization
        # Estimate within-interval torque association on training wells only.
        cols = ["wob_kn", "rpm", "torque_knm"]
        logged = np.log(training[cols].clip(lower=.01))
        grouping = [training.well, training.bit_run_start_ft, np.floor(training.footage_m / 10)]
        centered = logged - logged.groupby(grouping).transform("mean")
        self.elasticity = np.linalg.lstsq(centered.iloc[:, :2], centered.iloc[:, 2], rcond=None)[0]

    def torque(self, row, actions, elasticity=None):
        coeff = self.elasticity if elasticity is None else elasticity
        ratios = np.maximum(actions, .01) / row[:2]
        return row[TORQUE] * np.exp(np.log(ratios) @ coeff)

    @torch.no_grad()
    def compare(self, row, earlier, actions, name):
        mean, std, scale = self.normalization
        x = np.repeat(row[None, :], len(actions), axis=0)
        x[:, :2] = actions
        torque = self.torque(row, actions)
        x[:, TORQUE] = torque
        anchors = torch.from_numpy(((x - mean) / std).astype(np.float32))
        h = torch.zeros(1, WINDOW, len(FEATURES))
        present = torch.zeros(1, WINDOW, dtype=torch.bool)
        if len(earlier):
            h[0, -len(earlier):] = torch.from_numpy(((earlier - mean) / std).astype(np.float32))
            present[0, -len(earlier):] = True
        predictions = []
        for model in self.models[name]:
            context = model.encode(h, present).expand(len(actions), -1)
            predictions.append(model.predict(anchors, context).numpy().astype(np.float64) * scale)
        ensemble = np.stack(predictions, axis=1)
        rop, uncertainty = ensemble.mean(1), ensemble.std(1, ddof=1)
        bmse = energy(actions, torque, rop, row[DIAMETER])
        return ensemble, rop, uncertainty, torque, bmse


def grid(lo, hi):
    if np.any(lo > hi):
        return np.empty((0, 2))
    a, b = np.meshgrid(*(np.linspace(left, right, POLICY_SPECS["grid_points_per_control"])
                         for left, right in zip(lo, hi)))
    return np.column_stack((a.ravel(), b.ravel()))


class DecisionAgent:
    def __init__(self, perception, predictor):
        self.perception, self.predictor = perception, predictor

    def decide(self, policy, row, past, state, previous):
        lo, hi = state.lo.copy(), state.hi.copy()
        if previous is not None:
            lo, hi = np.maximum(lo, previous - state.ramp), np.minimum(hi, previous + state.ramp)
        model = "Sequence-only" if policy == "sequence_unconstrained" else "PhysDrill-Transformer"
        if policy == "guarded":
            candidates = grid(lo, hi)
        elif policy == "static_grid":
            bounds = np.array(POLICY_SPECS["static_box_kn_rpm"])
            candidates = grid(bounds[:, 0], bounds[:, 1])
        else:
            bounds = self.perception.bounds[:, :2]
            candidates = grid(np.minimum(bounds[0], row[:2]) * .75,
                              np.maximum(bounds[1], row[:2]) * 1.25)
        actions = np.concatenate((row[None, :2], candidates))
        preds, rop, sd, torque, bmse = self.predictor.compare(row, past, actions, model)
        delta = preds - preds[0]
        lower_gain = delta.mean(1) - POLICY_SPECS["uncertainty_multiplier"] * delta.std(1, ddof=1)
        conservative = rop - POLICY_SPECS["uncertainty_multiplier"] * sd
        ratio = np.divide(bmse, rop, out=np.full_like(bmse, np.nan), where=rop > 0)
        bounds_pass = ((actions >= lo - 1e-9) & (actions <= hi + 1e-9)).all(1)
        _, _, t_min, q_min, p_min = self.perception.bounds[0]
        _, _, t_max, q_max, p_max = self.perception.bounds[1]
        equipment_pass = ((torque >= t_min) & (torque <= t_max) &
                          (q_min <= row[FLOW] <= q_max) & (p_min <= row[SPP] <= p_max))
        physical_pass = np.isfinite(ratio) & (actions > 0).all(1) & (preds > 0).all(1)
        gate_pass = (lower_gain >= 0) & (conservative > 0) & (rop >= rop[0])
        robust_bmse = energy(actions, torque, conservative, row[DIAMETER])
        robust_ratio = np.divide(robust_bmse, conservative, out=np.full_like(bmse, np.nan),
                                 where=conservative > 0)
        full_pass = bounds_pass & equipment_pass & physical_pass & gate_pass & np.isfinite(robust_ratio)
        if policy == "guarded":
            eligible = (full_pass & (lower_gain > 0) & np.isfinite(robust_ratio[0]) &
                        (robust_ratio < robust_ratio[0]) & (robust_bmse <= robust_bmse[0]) &
                        (bmse <= bmse[0]))
            objective = robust_ratio
        elif policy == "static_grid":
            eligible = np.isfinite(ratio) & (rop >= rop[0]) & ((ratio < ratio[0]) | ~np.isfinite(ratio[0]))
            objective = ratio
        else:
            # Unconstrained sequence optimizer chooses speed even if action support fails.
            eligible = np.isfinite(rop) & (rop > rop[0])
            objective = -rop
        eligible[0] = False
        selected = int(np.argmin(np.where(eligible, objective, np.inf))) if eligible.any() else 0
        switched = selected != 0
        a = actions[selected]
        frozen_torque_bmse = energy(a[None, :], np.array([row[TORQUE]]),
                                    rop[selected:selected + 1], row[DIAMETER])[0]
        return {
            "policy": policy, "recommended": switched, "wob_kn": a[0], "rpm": a[1],
            "torque_knm": torque[selected], "rop_mph": rop[selected], "rop_sd_mph": sd[selected],
            "bmse_mpa": bmse[selected], "bmse_per_rop": ratio[selected],
            "fixed_torque_bmse_mpa": frozen_torque_bmse,
            "paired_ref_rop_mph": rop[0], "paired_ref_bmse_mpa": bmse[0], "paired_ref_bmse_per_rop": ratio[0],
            "rop_gain_lower_mph": lower_gain[selected],
            "candidate_count": len(candidates), "eligible_count": int(eligible.sum()),
            "out_of_bounds": not bounds_pass[selected], "equipment_out_of_support": not equipment_pass[selected],
            "physical_invalid": not physical_pass[selected], "rop_guard_failed": not gate_pass[selected],
            "guardrail_violation": not full_pass[selected],
            "wob_min_kn": lo[0], "wob_max_kn": hi[0], "rpm_min": lo[1], "rpm_max": hi[1],
            "candidate_nonpositive_rop_count": int(np.sum((preds[1:] <= 0).any(1))),
        }
