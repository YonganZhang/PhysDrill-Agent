# Data card

The target is rate of penetration (ROP). All columns ending in `_mph` use **metres per hour**. One sample represents a depth bin. The benchmark uses separate within-basin folds. No model trained exclusively on one basin was evaluated on the other.

| Blind ID | Source | Model rows | Training IDs | Validation |
|---|---|---:|---|---|
| 16A | [GDR 1283](https://gdr.openei.org/submissions/1283) · [10.15121/1776602](https://doi.org/10.15121/1776602) | 12,047 | 56, 78B | 16B |
| 56 | [GDR 1295](https://gdr.openei.org/submissions/1295) · [10.15121/1777170](https://doi.org/10.15121/1777170) | 10,133 | 78B, 16B | 16A |
| 78B | [GDR 1330](https://gdr.openei.org/submissions/1330) · [10.15121/1814488](https://doi.org/10.15121/1814488) | 9,566 | 16A, 16B | 56 |
| 16B | [GDR 1516](https://gdr.openei.org/submissions/1516) · [10.15121/1998591](https://doi.org/10.15121/1998591) | 11,357 | 16A, 56 | 78B |
| well1 | MSEEL, likely MIP-5H | 7,967 | well2 prefix | well2 suffix |
| well2 | MSEEL, likely MIP-3H | 7,712 | well1 prefix | well1 suffix |

## Inputs and transformations

[FORGE preparation](src/prepare.py) uses the Pason archives listed in SOURCES and [bit intervals](data/bit_runs.csv). It replaces −999.25, requires on-bottom drilling and positive load, speed, torque, flow and target, then takes channel medians in 0.25 m bins within bit runs. The loader drops missing predictors. Features in order are WOB (kN), rotary speed (rpm), run footage (m), measured depth (m), bit diameter (m), torque (kN·m), flow (L/min) and standpipe pressure (MPa). In 16A, 130 bins exceed the training maximum flow for that fold. The extreme values have no verified cause. The release preserves the original benchmark preprocessing.

[MSEEL preparation](src/results/mseel/prepare_external.py) retains the final branch after a depth reversal exceeding 100 ft. It filters off-bottom observations beyond 1 ft, sentinel codes and nonpositive key channels, then takes one-foot medians. A depth gap above 2 m resets the footage proxy. Actual bit runs are unknown. Differential pressure replaces bit diameter and hook load replaces flow. Inverse time of penetration, current and historical ROP, gamma and energy metrics are excluded from model inputs. Validation starts at floor(0.8 × source rows) with 128 preceding rows purged from training.

Conversions use 0.3048 m/ft, 4.448221615 kN/klbf, 1.355817948 kN·m per thousand ft·lbf, 0.006894757293 MPa/psi and 3.785411784 L/US gal. FORGE 16A torque uses ft·lbf. MSEEL units are working interpretations of channel magnitudes and the inverse-time check. The assumed 0.2159 m MSEEL diameter affects absolute surface energy. Its constant area factor cancels in paired percentage comparisons.

## Local access for MSEEL

Consult [DOE report 10.2172/1836651](https://doi.org/10.2172/1836651) and search [NETL EDX](https://edx.netl.doe.gov/) for DE-FE0024297. Ask the project steward for the one-foot channel exports and applicable terms. The [NETL drilling report](https://netl.doe.gov/sites/default/files/2018-01/fe0024297-july-aug-sep-2015.pdf) supports the likely well mapping by terminal depth. The input tables lack API well identifiers. Retain the file labels for comparability.

| Local file | Input rows | SHA-256 |
|---|---:|---|
| well1.csv | 7,999 | ebe846eab40626c95f4cdb5388847948b06e8e9f0cb4692c8444c6e1100d67f8 |
| well2.csv | 9,091 | 7085f487cd0c327555ad27ecafe9eb265174e4d33e1441c59f598752dbe0ffb4 |

The importer requires these exact bytes. An alternate export requires an independent mapping and validation. See [data terms](DATA_LICENSES.md).

## Display packets

[Manifest](results/v3_nonlinear/fig_packets/manifest.json) lists logical filenames, physical paths under data/fig_packets, columns, row counts and SHA-256 of **uncompressed** CSV bytes. SHA256SUMS.txt covers the files as stored. Eleven tables preserve their source CSV bytes, including model grids and isolated reference settings. The following two tables contain display transformations for external wells only.

- **fig2_depth_profiles** omits external WOB, RPM and torque. Measured ROP is present only as rounded five-bin medians in the two plotted windows. The added display_mae_mph retains window MAE computed before smoothing.
- **fig5_vertical_tracks** omits external torque and raw step sizes. WOB, RPM and ROP use rounded 13-point moving averages for every policy. BMSE uses the same window on log10(max(BMSE,1)) and is transformed back before storage.

Use the evaluation tables for numerical comparisons. The public display tracks cannot reproduce point-level external measurement errors, step thresholds or risk statistics. Full inputs and local replication are required for those checks.
