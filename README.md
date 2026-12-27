# When do neighbours help?

[![Tests](https://github.com/intilati/when-do-neighbours-help/actions/workflows/tests.yml/badge.svg)](https://github.com/intilati/when-do-neighbours-help/actions/workflows/tests.yml) · [Run in Colab](https://colab.research.google.com/github/intilati/when-do-neighbours-help/blob/main/notebooks/When_Do_Neighbours_Help.ipynb) · [View notebook](notebooks/When_Do_Neighbours_Help.ipynb) · [Pilot report](results/pilot.pdf)

What information does a graph classifier lose when it averages a node with its neighbours before learning? Consider a node with value 2 and neighbours averaging 0. Reverse those values and the average stays at 1. A classifier that receives only this average cannot distinguish the two cases.

This PyTorch experiment compares two ways to combine the same inputs under an identical parameter budget. In one model, a linear layer transforms the average. In the other, separate linear layers transform the node and its neighbourhood before concatenation.

![Early averaging and separate projections both pass 64 hidden units to the classifier.](docs/aggregation.svg)

## Results

The first four official splits give different answers on the two graphs. Separating the inputs gained **7.73 percentage points** over early averaging on Roman Empire and lost **0.72 points** on Amazon Ratings.

| Model | Roman Empire | Amazon Ratings |
|---|---:|---:|
| Node features only | 65.19 ± 0.21 | 41.52 ± 1.56 |
| Two-layer GCN | 46.39 ± 0.50 | **46.93 ± 0.18** |
| Early averaging | 67.46 ± 0.40 | 45.08 ± 0.24 |
| Separate projections | **75.19 ± 0.59** | 44.36 ± 0.51 |
| Shuffled neighbour summaries | 62.68 ± 0.37 | 38.67 ± 0.15 |

Mean test accuracy (%) ± sample standard deviation. Each row uses the same splits and the same starting weights within each split. [Pilot data](results/pilot.csv) · [Macro F1 and interpretation](results/pilot.md)

## Run the experiment

Use Python 3.12 in a virtual environment. The commands below use the CPU build of PyTorch on Linux. Run them from the cloned repository. The experiment runs entirely on CPU.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -v
python study.py --datasets roman_empire --splits 0 --models mix split --output quick_runs
python summarize.py quick_runs
```

The first run downloads the selected [benchmark files](https://github.com/yandex-research/heterophilous-graphs/tree/main/data) and verifies their checksums. To work offline, put the original `roman_empire.npz` and `amazon_ratings.npz` files in `data/`. To inspect the saved scores with Python alone, run `python summarize.py results/pilot.csv`.

See the [experiment protocol](docs/protocol.md) for the full commands, mathematical definitions, controls and limitations.

## What is in this repository?

| File | Purpose |
|---|---|
| [graph_data.py](graph_data.py) | Validate partitions, standardise features and construct sparse graph operators |
| [models.py](models.py) | Define the five comparison models and optional hidden-width variants |
| [study.py](study.py) | Train each model, select a checkpoint and evaluate once on the test mask |
| [summarize.py](summarize.py) | Recompute means, sample deviations and paired differences |
| [tests](tests) | Check numerical behaviour on tiny graphs and validate the saved measurements |

A separate [traffic scene graph example](traffic/README.md) builds a graph from COCO annotations and flags questionable boxes. It uses synthetic data and is independent of the benchmark results.

## Related work

The split model applies the idea of separate node and neighbour representations studied by [Zhu et al. (2020)](https://arxiv.org/abs/2006.11468). [Kipf and Welling (2017)](https://arxiv.org/abs/1609.02907) describe the GCN baseline. Both datasets and the official masks come from [Platonov et al. (2023)](https://arxiv.org/abs/2302.11640). This study uses its own training protocol, so compare the models within this study.
