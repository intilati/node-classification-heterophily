# Results from the four-split pilot

[One-page report](pilot.pdf) · [Per-run metrics](pilot.csv)

**Separating node and neighbour information helped on the word graph. The product graph favoured the two-layer GCN.** The effect of separation is measured against averaging, using the same number of learned weights and the same one-hop inputs.

| Model | Roman Empire accuracy | Roman Empire macro F1 | Amazon Ratings accuracy | Amazon Ratings macro F1 |
|---|---:|---:|---:|---:|
| Self only | 65.19 ± 0.21 | 51.04 ± 0.22 | 41.52 ± 1.56 | 26.58 ± 2.29 |
| Plain GCN | 46.39 ± 0.50 | 40.10 ± 1.01 | **46.93 ± 0.18** | **33.72 ± 0.93** |
| Early averaging | 67.46 ± 0.40 | 57.09 ± 0.98 | 45.08 ± 0.24 | 31.22 ± 0.73 |
| Separate projections | **75.19 ± 0.59** | **66.20 ± 0.82** | 44.36 ± 0.51 | 30.31 ± 0.72 |
| Shuffled neighbourhoods | 62.68 ± 0.37 | 47.41 ± 0.67 | 38.67 ± 0.15 | 21.16 ± 0.80 |

Entries are test percentages, reported as mean ± sample standard deviation over official splits 0–3. Each split uses one matched seed across models. There are 40 training runs in the pilot.

**Roman Empire.** The task is to predict a word's syntactic role. About 4.7% of edges connect equal labels. Keeping the two sources separate gained 7.73 percentage points over averaging and won on all four splits. This is consistent with the idea that context can help classify a word even when its neighbours play different grammatical roles.

**Amazon Ratings.** The task is to predict one of five product rating groups. About 38.0% of edges connect equal labels. The separate model trailed averaging by 0.72 points on average and won on one split. The plain two-layer GCN had the highest mean accuracy among the tested variants.

**Control.** Randomly reassigning the neighbour means reduced the separate model's accuracy by 12.51 points on Roman Empire and 5.69 points on Amazon Ratings. The pairing of nodes and neighbourhoods carried useful information in both tasks.

**Limits.** Two graphs cannot establish that label agreement caused the difference. They also differ in density, features and target classes. A simple GCN with no residual path or normalisation layers is a limited baseline. The pilot covers four of ten public splits, the splits share nodes, and one training recipe was used throughout. These are exploratory measurements. The method builds on existing work in separating node and neighbour features.

Run `python summarize.py results/pilot.csv` from the repository root to recompute the summaries.
