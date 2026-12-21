# PhysDrill-Agent

This repository provides a cross-well benchmark for predicting drilling rate of penetration (ROP) and replaying changes in weight on bit (WOB) and rotary speed. It includes 18 frozen PhysDrill-v3 checkpoints, four processed Utah FORGE wells, six-fold evaluation tables and the code for two additional MSEEL folds.

## Quick check

Use Python 3.10 on Linux. Install the dependencies once. The checks run offline on CPU.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install -r requirements.txt
sha256sum --quiet -c SHA256SUMS.txt
python scripts/smoke_test.py
python scripts/sanitize_check.py
python scripts/comparison.py
```

The smoke test loads all 18 checkpoints and checks ROP, MAE, RMSE and signed derivatives on 129,309 FORGE well-seed observations. It also verifies the external summary tables and 13 display packets. External point predictions require separately obtained inputs.

## Repository guide

| Path | Contents |
|---|---|
| [Model](src/results/v3_nonlinear/model3.py) | 128-step history encoder, context-conditioned nonnegative weights and WOB–RPM product branch |
| [Replay](src/results/v3_nonlinear/work.py) | Perception, prediction and decision stages, ablations, threshold sweep and matched coverage |
| [Independent evaluation](src/results/v3_nonlinear/independent.py) | Operational tails, changes between adjacent metres and four alternative predictors |
| [Checkpoints](checkpoints/v3_nonlinear) | Per-fold feature order, training normalization, validation decisions, weight hashes and fitted weights |
| [Results](results/v3_nonlinear) | Seed-level results, fold averages, block intervals, curvature diagnostics and replay bias |
| [Figure inputs](data/fig_packets) | Public display tables for the [figure scripts](figures) and [reference images](assets) |

## Interpretation

The two benchmark matrices share 13 baselines. The comparison script combines those baselines with V2 and V3 into 15 models × 6 folds × 3 seeds. V3 macro MAE is 28.009 m/h for FORGE and 9.163 m/h for MSEEL. V3 had higher MAE than V2 on 16B. The monotonic derivative checks hold history and other inputs fixed. They do not validate the response to interventions that also change torque or formation conditions.

All action results are **offline paired counterfactual estimates**. The terms “safe” and “eligible” in the supplied illustrations refer only to the implemented rules. On 16B all four alternative predictors estimated lower mean ROP on accepted actions. Extreme adjacent control changes became more frequent on all three replay wells. Field efficacy and operational safety remain unverified. Do not use this code for live rig control.

Read the [reproduction guide](REPRODUCE.md), [data card](DATA_CARD.md) and [source licenses](DATA_LICENSES.md) before training. Original software is released under the [MIT license](LICENSE).
