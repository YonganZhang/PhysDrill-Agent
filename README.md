<div align="center">

# PhysDrill-Agent

**Physics-structured monotonic deep learning for cross-well rate-of-penetration prediction and safety-constrained drilling parameter optimization**

[![Journal](https://img.shields.io/badge/Target%20Journal-Geoenergy%20Science%20and%20Engineering-1f6feb?style=for-the-badge)](https://www.sciencedirect.com/journal/geoenergy-science-and-engineering)
[![License: MIT](https://img.shields.io/badge/License-MIT-2ea043?style=for-the-badge)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-3776ab?style=for-the-badge&logo=python&logoColor=white)](requirements.txt)
[![Checkpoints](https://img.shields.io/badge/Frozen%20Models-18%20PhysDrill--v3-6f42c1?style=for-the-badge)](checkpoints/v3_nonlinear)

*Yongan Zhang, An Gong, Yizheng Li\*, Youzhuang Sun\*, Yuntian Chen\**  
The Hong Kong Polytechnic University · China University of Petroleum (East China) · Eastern Institute of Technology, Ningbo

</div>

---

<p align="center">
  <img src="assets/fig1_architecture.png" alt="PhysDrill-Agent Architecture" width="100%"/>
</p>

## Overview

Accurate rate-of-penetration (ROP) prediction and safe drilling parameter optimization are vital for lowering deep hydrocarbon and geothermal well construction costs, yet cross-well geological variation routinely destabilizes purely data-driven sequence models and collapses rigid physical threshold gates. **PhysDrill-Agent** couples three modular components across two contrasting public real-well basins—**Utah FORGE** crystalline granite geothermal wells and **MSEEL** horizontal shale gas wells:

- **Context-Modulated Nonlinear Monotonic Physics Layer** — Fuses non-negative-weight monotonic representations with a multiplicative WOB–RPM rock-breaking synergy term, eliminating rigid-gate zero collapse while preserving zero fixed-context local monotonic violation and curved 3D response topography.
- **Causal Drilling Sequence Memory Encoder** — Encodes strictly prior 128-step surface drilling history (excluding ROP targets) via patched self-attention to track lithological transitions and cumulative wear.
- **Safety-Constrained Multi-Agent Decision Workflow** — Coordinates formation-state sensing, ensemble uncertainty discounting, and dynamic search-window contraction, audited by decoupled operational risk metrics and four frozen cross-family reference models.

## Key Benchmark Results

Whole-well blind holdout macro averages across 15 model configurations × 6 real wells × 3 random seeds:

| Model | Utah FORGE MAE (m/h) | Utah FORGE $R^2$ | FORGE Viol (%) | MSEEL MAE (m/h) | MSEEL $R^2$ | MSEEL Viol (%) |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost | 27.8 | 0.243 | 34.0 | 9.68 | 0.627 | 10.1 |
| BiLSTM | 29.3 | −0.566 | 83.3 | 8.21 | 0.684 | 29.1 |
| PatchTST | 30.0 | −0.921 | 87.5 | 9.26 | 0.613 | 45.4 |
| DCDNN (rigid gate) | 45.6 | −0.866 | 0.01 (collapse) | 46.3 | −6.16 | 12.2 (collapse) |
| PhysDrill-v1 (soft penalty) | 27.5 | 0.175 | 20.0 | 11.2 | 0.387 | 3.8 |
| Static-Structured | 28.7 | 0.220 | 0.0 | 8.97 | 0.637 | 0.0 |
| **PhysDrill-v3 (Ours)** | **28.0** | **0.205** | **0.0** | **9.16** | **0.605** | **0.0** |

In offline counterfactual parameter optimization across three blind wells (16B, W1, W2), **PhysDrill-Agent** reduces matched-interval multivariate operating deviation and abnormal high-torque exposure by roughly **45%–97%** relative to static-grid and unconstrained sequence optimizers, cuts active-interval bit mechanical specific energy (BMSE) by **8.0%–14.1%** in continuous shale with unanimous positive corroboration across four independent reference models (CatBoost, XGBoost, LightGBM, BiLSTM), and defaults conservatively to field parameter retention across more than nine-tenths of high-uncertainty granite well 16B.

<details>
<summary><b>Preview Main Figures (Fig. 2 – Fig. 5)</b></summary>
<br/>
<p align="center"><img src="assets/fig2_cross_well_rop_profile.png" alt="Fig 2 Cross-well ROP tracking" width="95%"/></p>
<p align="center"><img src="assets/fig3_physics_response_pdp.png" alt="Fig 3 3D rock-breaking response surfaces" width="95%"/></p>
<p align="center"><img src="assets/fig4_agent_safety_mechanism.png" alt="Fig 4 Multi-agent safety screening" width="95%"/></p>
<p align="center"><img src="assets/fig5_vertical_optimization_tracks.png" alt="Fig 5 Full-well vertical optimization tracks" width="90%"/></p>
</details>

## Quick Start (Offline CPU Verification)

All core integrity checks, frozen-weight inference, monotonic derivative tests, and benchmark summaries run offline on CPU in Linux (Python 3.10):

```bash
# 1. Install dependencies
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1
python -m pip install -r requirements.txt

# 2. Verify archive integrity (68 frozen checkpoints, benchmark tables, and figure packets)
sha256sum --quiet -c SHA256SUMS.txt

# 3. Run offline smoke test, privacy hygiene check, and 15-model comparison audit
python scripts/smoke_test.py
python scripts/sanitize_check.py
python scripts/comparison.py
```

`scripts/smoke_test.py` loads all 18 frozen `PhysDrill-v3` checkpoints, verifies positive ROP predictions and zero three-channel local monotonic violations across 129,309 Utah FORGE well-seed observations, and validates all summary tables and display packets. See [REPRODUCE.md](REPRODUCE.md) for full training, counterfactual replay, and figure-regeneration workflows.

## Repository Structure

| Path | Contents |
|---|---|
| [`src/results/v3_nonlinear/model3.py`](src/results/v3_nonlinear/model3.py) | 128-step causal sequence encoder, context-modulated non-negative monotonic MLP, and WOB–RPM synergy branch |
| [`src/results/v3_nonlinear/work.py`](src/results/v3_nonlinear/work.py) | Multi-agent sensing, uncertainty-discounted optimization, ablations, $k$-sweep, and matched-coverage controls |
| [`src/results/v3_nonlinear/independent.py`](src/results/v3_nonlinear/independent.py) | Decoupled operational risk audit, adjacent-depth jump diagnostics, and four-model independent rescoring |
| [`checkpoints/v3_nonlinear/`](checkpoints/v3_nonlinear) | 18 frozen `PhysDrill-v3` model weights, per-fold feature scalers, and validation-locked configurations |
| [`data/forge/`](data/forge) | Curated Utah FORGE depth-binned benchmark datasets (wells 16A, 16B, 56, 78B; DOE GDR open data) |
| [`data/fig_packets/`](data/fig_packets) | 13 verified plotting and audit data packets powering [`figures/`](figures) and [`assets/`](assets) |
| [`results/v3_nonlinear/`](results/v3_nonlinear) | Complete seed-level metrics, fold means, bootstrap intervals, 3D curvature metrics, and bias audits |
| [`DATA_CARD.md`](DATA_CARD.md) · [`DATA_LICENSES.md`](DATA_LICENSES.md) | Upstream data DOIs, preprocessing rules, and MSEEL licensing boundaries |

## Data Licensing & Scientific Scope

- **Upstream Data Compliance**: Curated Utah FORGE benchmark tables derive from public U.S. Department of Energy Geothermal Data Repository releases (`10.15121/1776602`, `10.15121/1777170`, `10.15121/1814488`, `10.15121/1998591`). To honor upstream licensing terms for the MSEEL horizontal shale wells (`10.2172/1836651`), raw and cleaned MSEEL logs are **not redistributed**; official retrieval guidance and deterministic preprocessing scripts are documented in [DATA_CARD.md](DATA_CARD.md) and [DATA_LICENSES.md](DATA_LICENSES.md).
- **Offline Research Scope**: All parameter optimization metrics are offline paired counterfactual diagnostics under fixed-bit-area and training-well log-elasticity torque assumptions. On granite well 16B, all four independent reference models predict negative mean ROP shifts on active intervals, and adjacent control-change rates exceed field baselines across replay wells. This codebase is intended strictly for reproducible research and must not be deployed directly for live rig control without field-validated torque-and-drag mechanics, ramp-rate smoothing, and driller-in-the-loop shadow trials.

## Citation

If you find this benchmark or codebase useful, please cite:

```bibtex
@article{zhang2026physdrill,
  title   = {Physics-structured monotonic deep learning for cross-well rate-of-penetration prediction and safety-constrained drilling parameter optimization},
  author  = {Zhang, Yongan and Gong, An and Li, Yizheng and Sun, Youzhuang and Chen, Yuntian},
  journal = {Geoenergy Science and Engineering},
  year    = {2026},
  note    = {Submitted}
}
```

## License

Original source code is released under the [MIT License](LICENSE). Upstream drilling datasets remain subject to their respective provider terms detailed in [DATA_LICENSES.md](DATA_LICENSES.md).
