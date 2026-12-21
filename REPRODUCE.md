# Reproduction guide

Run commands at the repository root with Python assertions enabled. The CPU check requires no private data. Training all six folds requires authorized MSEEL inputs and a CUDA GPU.

## 1. Check the archived experiment

Follow the [quick check](README.md#quick-check) or use the CPU image.

```bash
docker build -t physdrill-cpu .
docker run --rm --network none physdrill-cpu
```

The image installs packages at build time, copies an explicit set of public artifacts and runs the smoke test at build and startup. No external mounted data or credentials are required for that test. For a capsule, use the same image and run `python scripts/smoke_test.py` in the code directory. The Dockerfile targets Linux x86-64. No hosted capsule is required.

The smoke test uses the checkpoints in each fold's neural.json, the normalizer in choice.json and the feature order used in training. Remaining candidates in choice.json document validation trials and are excluded from the released weights. selection.json records the original training source digests. The distributed training launcher accepts any available CUDA device. The model definition is byte-identical to the frozen definition.

`python scripts/comparison.py` writes output/comparison_15.csv. It checks all 234 shared baseline rows before adding the 18 V3 runs. Runtime fields describe the original hardware. The seed-mean metrics in fold_means.csv differ from evaluating the mean prediction in ensemble.csv. The site averages in macro.csv give each well equal weight. Paired intervals use 5,000 draws of 100 m blocks within each well.

## 2. Rebuild inputs and train

The preparation and extended smoke checks run on CPU. For full retraining on a CUDA host, install the CUDA 13.0 build of PyTorch 2.14.1 first, then install requirements.txt. The reference device was an RTX 5080. Alternatively, create a Python 3.10 environment with environment.yml and verify the installed PyTorch build matches your driver.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1
python -m pip install -r requirements.txt
python scripts/reproduce.py --prepare-only --run forge_inputs --download-forge
python scripts/reproduce.py --prepare-only --run input_check --mseel-dir private
python scripts/smoke_test.py --external-dir runs/input_check/results/mseel
python scripts/reproduce.py --run experiment --mseel-dir private
```

The first preparation command downloads GDR archives and rebuilds the four parquets. It is optional. The default workflow uses the distributed FORGE parquets. Pass --download-forge on the full command to rebuild from source. The second command validates external file digests, purges the train–validation boundary and checks training-only operational thresholds. Place the two authorized files described in [DATA_CARD.md](DATA_CARD.md) in the ignored private directory. The project does not fetch them.

Every invocation stages the source in a new runs directory. Choose a fresh run name for each attempt. Do not share the run tree. It contains input copies, private well logs and raw intermediate traces. Keep the source tree unchanged when comparing trials.

1. The launcher fits legacy DNN, DCDNN, CatBoost, Smooth-DCDNN and sequence models in separate processes. Historical drivers may also fit diagnostic variants outside the 15-model comparison.
2. The V2 stage fits RF, XGBoost, LightGBM, BiLSTM, TCN, PatchTST, the static structured head, the unconstrained sequence model and the V2 head. V3 compares two validation configurations at seed 17. Their objective is MAE and RMSE divided by the corresponding V1 validation values and summed. The selected configuration is fitted at seeds 41 and 73. The launcher freezes the six folds before test scoring.
3. Each fold writes its own predictions. Replay uses the frozen V3 ensemble on 16B, well1 and well2. A 9 × 9 grid, state-dependent bounds, a training-only local torque proxy and optional history writeback determine each simulated action. The k sweep covers 0 to 2 in increments of 0.25. The audit compares the accepted actions with CatBoost, XGBoost, LightGBM and BiLSTM.
4. Local tables appear under runs/experiment/results/v3_nonlinear. The launcher computes bias_audit.csv from the frozen reference and action trajectories. It also emits comparison_15.csv and display tables in the parent results directory. Floating point kernels, hardware and training times can differ across installations.

## 3. Read or regenerate the illustrations

The PNGs in assets are the reference copies. The four supplied scripts read either CSV or gzip-compressed CSV and write to output/figures. Their compatibility helper uses locally installed serif fonts. Font metrics and rounding in the public external display tracks can produce small rendering differences.

```bash
MPLBACKEND=Agg python figures/plot_fig2.py
MPLBACKEND=Agg python figures/plot_fig3.py
MPLBACKEND=Agg python figures/plot_fig4.py
MPLBACKEND=Agg python figures/plot_fig5.py
```

Use the public display format for the plotting scripts. To create that format again from a private replication, run the following command.

```bash
python scripts/public_packets.py runs/experiment/results/v3_nonlinear/fig_packets output/display output/display_manifest.json
```

The plotting scripts read data/fig_packets by default. Numerical audits use unsmoothed predictions and full local replay data. Figure 1 is supplied as a reference image.
