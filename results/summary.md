# Node Classification Under Heterophily

[Per-run CSV](runs.csv) · [Protocol](../docs/protocol.md) · [Report](report.pdf)

Each estimate uses ten official splits. Within a split, the score is the mean of three seeds (2026, 2027, 2028). The ± value is the sample standard deviation across the ten split means. Seed SD is the average of the ten within-split accuracy standard deviations in percentage points.

## Paired differences in test accuracy

Subtract the comparison model from the 32/32 model on the same split and seed. Positive values favour 32/32. Wins, ties and losses count splits after averaging the three paired differences.

| 32/32 compared with | Roman Empire (pp) | W / T / L | Amazon Ratings (pp) | W / T / L |
|---|---:|---:|---:|---:|
| Node features only (64/0) | +10.02 | 10 / 0 / 0 | +3.74 | 10 / 0 / 0 |
| GCN | +29.04 | 10 / 0 / 0 | -2.38 | 0 / 0 / 10 |
| GraphSAGE-Mean | +0.03 | 4 / 0 / 6 | -1.48 | 0 / 0 / 10 |
| Early averaging | +8.04 | 10 / 0 / 0 | -0.08 | 5 / 0 / 5 |
| Shuffled neighbours | +12.34 | 10 / 0 / 0 | +6.17 | 10 / 0 / 0 |
| 48/16 | +0.39 | 8 / 0 / 2 | +0.63 | 8 / 0 / 2 |
| 16/48 | +1.78 | 10 / 0 / 0 | -0.65 | 0 / 1 / 9 |
| Neighbour mean only (0/64) | +33.45 | 10 / 0 / 0 | -1.46 | 0 / 0 / 10 |

![Separate projections versus averaging by split](../docs/differences.svg)

## Roman Empire

| Model (node/mean units) | Parameters | Test accuracy (%) | Macro F1 (%) | Seed SD (pp) |
|---|---:|---:|---:|---:|
| Node features only (64/0) | 20,434 | 65.09 ± 0.51 | 51.12 ± 0.65 | 0.21 |
| GCN | 20,434 | 46.07 ± 0.40 | 39.82 ± 0.50 | 0.34 |
| GraphSAGE-Mean | 20,402 | 75.08 ± 0.34 | 66.95 ± 0.46 | 0.28 |
| Early averaging | 20,434 | 67.06 ± 0.43 | 56.53 ± 0.69 | 0.30 |
| Separate projections (32/32) | 20,434 | 75.10 ± 0.55 | 65.88 ± 0.71 | 0.21 |
| Shuffled neighbours | 20,434 | 62.76 ± 0.33 | 48.09 ± 0.53 | 0.31 |
| 48/16 | 20,434 | 74.71 ± 0.49 | 64.99 ± 0.63 | 0.25 |
| 16/48 | 20,434 | 73.33 ± 0.62 | 64.12 ± 0.71 | 0.36 |
| Neighbour mean only (0/64) | 20,434 | 41.65 ± 0.44 | 30.18 ± 0.61 | 0.27 |

## Amazon Ratings

| Model (node/mean units) | Parameters | Test accuracy (%) | Macro F1 (%) | Seed SD (pp) |
|---|---:|---:|---:|---:|
| Node features only (64/0) | 19,589 | 41.05 ± 0.78 | 26.09 ± 1.40 | 0.81 |
| GCN | 19,589 | 47.16 ± 0.52 | 34.68 ± 0.83 | 0.50 |
| GraphSAGE-Mean | 19,557 | 46.26 ± 0.54 | 33.59 ± 1.01 | 0.71 |
| Early averaging | 19,589 | 44.86 ± 0.51 | 31.17 ± 0.57 | 0.49 |
| Separate projections (32/32) | 19,589 | 44.79 ± 0.68 | 31.32 ± 1.15 | 0.56 |
| Shuffled neighbours | 19,589 | 38.62 ± 0.37 | 21.66 ± 0.49 | 0.42 |
| 48/16 | 19,589 | 44.16 ± 0.79 | 30.32 ± 1.05 | 0.66 |
| 16/48 | 19,589 | 45.44 ± 0.71 | 32.15 ± 1.05 | 0.39 |
| Neighbour mean only (0/64) | 19,589 | 46.25 ± 0.50 | 33.14 ± 0.88 | 0.43 |

The splits share nodes. The variation here describes these benchmarks. It cannot establish what caused a difference between the two datasets. Only the validation loss selected training checkpoints. All widths are reported.

The [seed 2026 replication](replication/seed2026.csv) is a separate cross-machine check. The 540 runs also exclude the [original pilot](archive/pilot.csv) and [follow-up](archive/followup.csv). Those used one seed per split. The archived files have overlapping settings with the new experiment and must be analysed separately.
