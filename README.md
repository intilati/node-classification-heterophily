# When do neighbours help?

[![Tests](https://github.com/intilati/when-do-neighbours-help/actions/workflows/tests.yml/badge.svg)](https://github.com/intilati/when-do-neighbours-help/actions/workflows/tests.yml) · [Run in Colab](https://colab.research.google.com/github/intilati/when-do-neighbours-help/blob/main/notebooks/When_Do_Neighbours_Help.ipynb) · [View notebook](notebooks/When_Do_Neighbours_Help.ipynb) · [One-page report](results/report.pdf) · [Original pilot](results/pilot.pdf)

What information does a graph classifier lose when it averages a node with its neighbours before learning? Consider a node with value 2 and neighbours averaging 0. Reverse those values and the average stays at 1. A classifier that receives only this average cannot distinguish the two cases.

This PyTorch experiment compares two ways to combine the same inputs under an identical parameter budget. In one model, a linear layer transforms the average. In the other, separate linear layers transform the node and its neighbourhood before concatenation.

![Early averaging and separate projections both pass 64 hidden units to the classifier.](docs/aggregation.svg)

## Results across all ten splits

Separate projections beat early averaging on every Roman Empire split. The mean gain was **8.07 percentage points**. The Amazon Ratings result was mixed. Separate projections won on 4 splits, tied on 1 and lost on 5. The mean change was **-0.10 points**.

![Separate projections minus averaging, in percentage points, for all ten official splits](docs/differences.svg)

| Model | Roman Empire | Amazon Ratings |
|---|---:|---:|
| Node features only | 65.21 ± 0.49 | 41.10 ± 1.15 |
| Two-layer GCN | 46.06 ± 0.56 | **47.17 ± 0.71** |
| Early averaging | 67.14 ± 0.61 | 44.84 ± 0.77 |
| Separate projections | **75.21 ± 0.63** | 44.74 ± 1.29 |
| Shuffled neighbour summaries | 62.70 ± 0.57 | 38.64 ± 0.40 |

Mean test accuracy (%) ± sample standard deviation, from 100 runs. The five models use the same split and initial weights within each comparison. The word graph and product graph also differ in features, density and target classes, so the experiment cannot identify label agreement alone as the reason for the difference.

[Full results and macro F1](results/summary.md) · [Pilot, splits 0–3](results/pilot.md) · [Follow-up, splits 4–9](results/followup.csv)

## Run the experiment

Use Python 3.12 in a virtual environment. The commands below use the CPU build of PyTorch on Linux. Run them from the cloned repository. The experiment runs entirely on CPU.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -v
python study.py --datasets roman_empire --splits 0 --models mix split --output quick_runs
python summarize.py quick_runs
```

The first run downloads the selected [benchmark files](https://github.com/yandex-research/heterophilous-graphs/tree/main/data) and verifies their checksums. To work offline, put the original `roman_empire.npz` and `amazon_ratings.npz` files in `data/`. To inspect the saved scores with Python alone, run `python summarize.py results`. To verify the figure and tables from the two CSVs, run `python build_results.py --check`.

See the [experiment protocol](docs/protocol.md) for the full commands, mathematical definitions, controls and limitations.

## What is in this repository?

| File | Purpose |
|---|---|
| [graph_data.py](graph_data.py) | Validate partitions, standardise features and construct sparse graph operators |
| [models.py](models.py) | Define the five comparison models and optional hidden-width variants |
| [study.py](study.py) | Train each model, select a checkpoint and evaluate once on the test mask |
| [summarize.py](summarize.py) | Recompute means, sample deviations and paired differences |
| [build_results.py](build_results.py) | Generate the ten-split tables and chart from the two CSVs |
| [tests](tests) | Check numerical behaviour on tiny graphs and validate the saved measurements |

A separate [traffic scene graph example](traffic/README.md) builds a graph from COCO annotations and flags questionable boxes. It uses synthetic data and is independent of the benchmark results.

## Related work

The split model applies the idea of separate node and neighbour representations studied by [Zhu et al. (2020)](https://arxiv.org/abs/2006.11468). [Kipf and Welling (2017)](https://arxiv.org/abs/1609.02907) describe the GCN baseline. Both datasets and the official masks come from [Platonov et al. (2023)](https://arxiv.org/abs/2302.11640). This study uses its own training protocol, so compare the models within this study.
