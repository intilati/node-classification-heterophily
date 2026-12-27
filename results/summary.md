# All ten official splits

Splits 0–3 form the original pilot. Splits 4–9 repeat the same comparison without changing the learning rate, model width, training budget or checkpoint criterion.

[Pilot CSV](pilot.csv) · [Follow-up CSV](followup.csv) · [Protocol](../docs/protocol.md)

## Separate projections minus early averaging

| Graph | Pilot (pp) | Follow-up (pp) | All splits (pp) | Wins / ties / losses |
|---|---:|---:|---:|---:|
| Roman Empire | +7.73 | +8.30 | +8.07 | 10 / 0 / 0 |
| Amazon Ratings | -0.72 | +0.32 | -0.10 | 4 / 1 / 5 |

A positive difference favours separate projections. Differences are computed in percentage points from the unrounded accuracies of two runs with the same graph, split and seed. A tie means exactly equal test accuracy.

![Paired accuracy differences for each of the ten splits](../docs/differences.svg)

## Roman Empire

| Model | Accuracy (%) | Macro F1 (%) |
|---|---:|---:|
| Node features only | 65.21 ± 0.49 | 51.28 ± 0.57 |
| Two-layer GCN | 46.06 ± 0.56 | 39.71 ± 0.84 |
| Early averaging | 67.14 ± 0.61 | 56.77 ± 0.85 |
| Separate projections | 75.21 ± 0.63 | 65.97 ± 0.97 |
| Shuffled neighbour summaries | 62.70 ± 0.57 | 47.85 ± 0.74 |

## Amazon Ratings

| Model | Accuracy (%) | Macro F1 (%) |
|---|---:|---:|
| Node features only | 41.10 ± 1.15 | 26.23 ± 1.95 |
| Two-layer GCN | 47.17 ± 0.71 | 34.40 ± 1.09 |
| Early averaging | 44.84 ± 0.77 | 31.29 ± 1.16 |
| Separate projections | 44.74 ± 1.29 | 30.66 ± 2.61 |
| Shuffled neighbour summaries | 38.64 ± 0.40 | 21.25 ± 1.05 |

The tables give means and sample standard deviations across ten overlapping partitions, with one initialisation per partition. These numbers summarise performance on two graphs. They do not estimate uncertainty across new graphs.

## Recompute

Run `python summarize.py results` for both phases, or `python summarize.py results/followup.csv` for the follow-up alone. Run `python build_results.py --check` to check the tables and figure against the CSVs. All three commands use only the Python standard library.
