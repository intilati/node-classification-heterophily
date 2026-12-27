# Node Classification Under Heterophily

[![Tests](https://github.com/intilati/node-classification-heterophily/actions/workflows/tests.yml/badge.svg)](https://github.com/intilati/node-classification-heterophily/actions/workflows/tests.yml) · [Run in Colab](https://colab.research.google.com/github/intilati/node-classification-heterophily/blob/main/notebooks/When_Do_Neighbours_Help.ipynb) · [Notebook](notebooks/When_Do_Neighbours_Help.ipynb) · [One-page report](results/report.pdf) · [Results](results/summary.md)

This project investigates whether learning separate representations for node and neighbourhood features improves node classification on heterophilous graphs, where adjacent nodes often have different labels.

The original experiment compared five models on Roman Empire and Amazon Ratings with identical parameter budgets and ten official data splits. The extended study adds GraphSAGE-Mean, varies the number of hidden units assigned to each input and repeats every comparison with three random seeds.

## When do neighbours help?

Both classifiers below use the same inputs and number of trainable parameters. Early averaging combines a node's features with the mean of its neighbours' features before learning. The second classifier learns a separate projection for each input.

![Two ways to use the same 64 hidden units](docs/aggregation.svg)

**Roman Empire.** Separate projections improved mean test accuracy by **+8.04 percentage points** over early averaging and won on all ten splits. GraphSAGE-Mean gave nearly the same accuracy and higher macro F1.

**Amazon Ratings.** The mean difference was **-0.08 percentage points**, with five splits favouring each approach. The two-layer GCN had the highest mean accuracy. Neighbour information still helped. The 32/32 model beat the node-only model by 3.74 points.

![Accuracy difference for each split after averaging three paired seeds](docs/differences.svg)

## Test accuracy

| Model | Roman Empire | Amazon Ratings |
|---|---:|---:|
| Node features only (64/0) | 65.09 ± 0.51 | 41.05 ± 0.78 |
| GCN | 46.07 ± 0.40 | **47.16 ± 0.52** |
| GraphSAGE-Mean | 75.08 ± 0.34 | 46.26 ± 0.54 |
| Early averaging | 67.06 ± 0.43 | 44.86 ± 0.51 |
| Separate projections (32/32) | **75.10 ± 0.55** | 44.79 ± 0.68 |
| Shuffled neighbours | 62.76 ± 0.33 | 38.62 ± 0.37 |
| 48/16 | 74.71 ± 0.49 | 44.16 ± 0.79 |
| 16/48 | 73.33 ± 0.62 | 45.44 ± 0.71 |
| Neighbour mean only (0/64) | 41.65 ± 0.44 | 46.25 ± 0.50 |

Each cell gives the mean test accuracy (%) ± sample standard deviation across ten splits, after averaging three seeds within each split. Differences use unrounded scores. The [540 runs](results/runs.csv) cover nine configurations on two graphs. GraphSAGE has 32 fewer parameters than the other models, a difference below 0.2%.

**Width ablation.** The first number counts units for the node and the second counts units for the neighbour mean. On Roman Empire, 32/32 performed best among the five allocations. On Amazon Ratings, mean accuracy increased as more units went to the neighbours, from 41.05% at 64/0 to 46.25% at 0/64.

The two graphs differ in density, feature meaning and prediction task. These experiments cannot isolate heterophily as the reason for the difference.

## Run the experiment

Use Python 3.12 in a virtual environment. The following Linux CPU example trains the primary pair on Roman Empire split 0.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -v
python study.py --datasets roman_empire --splits 0 --models mix split --seeds 2026 --output quick_runs
python summarize.py quick_runs
```

The first run downloads and checks the [benchmark data](https://github.com/yandex-research/heterophilous-graphs/tree/main/data). For offline training, place the original `roman_empire.npz` and `amazon_ratings.npz` files in `data/`.

To check the published results with the Python standard library alone, run `python summarize.py results` and `python build_results.py --check`. The [protocol](docs/protocol.md) includes the full reproduction command, parameter counts and training settings. [Full results](results/summary.md) include macro F1, seed variation and paired comparisons.

## Code

| File | Purpose |
|---|---|
| [graph_data.py](graph_data.py) | Validate the splits and build sparse graph operators |
| [models.py](models.py) | Define the classifiers and hidden-unit allocations |
| [study.py](study.py) | Train models and select checkpoints by validation loss |
| [summarize.py](summarize.py) | Average seeds within splits and calculate paired differences |
| [build_results.py](build_results.py) | Check all 540 records and rebuild the tables and figure |
| [tests](tests) | Check the graph operations, training, notebook and saved results |

## Related work

[Zhu et al. (2020)](https://arxiv.org/abs/2006.11468) study separate representations for nodes and neighbours. [Kipf and Welling (2017)](https://arxiv.org/abs/1609.02907) and [Hamilton et al. (2017)](https://arxiv.org/abs/1706.02216) describe GCN and GraphSAGE. [Platonov et al. (2023)](https://arxiv.org/abs/2302.11640) provide both datasets and splits. All comparisons here use the same training recipe within this study.
