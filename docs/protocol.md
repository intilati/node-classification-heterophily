# Experimental protocol

The primary comparison is **separate projections (32/32) versus early averaging**. Both see the same node and one-hop neighbour features and have identical parameter counts. The width experiment changes only how the 64 units are divided. GCN and GraphSAGE use two hops and provide additional baselines.

## Datasets

| Graph | Task | Nodes | Undirected edges | Same-label edges | Train / validation / test |
|---|---|---:|---:|---:|---:|
| Roman Empire | Word syntactic role, 18 classes | 22,662 | 32,927 | 4.69% | 11,331 / 5,665 / 5,666 |
| Amazon Ratings | Product rating group, 5 classes | 24,492 | 93,050 | 38.04% | 12,246 / 6,123 / 6,123 |

Both graphs have 300 features per node. The [benchmark authors](https://github.com/yandex-research/heterophilous-graphs/tree/main/data) provide ten train, validation and test splits. The loader checks file hashes, disjoint masks and edge IDs. It adds the reverse of each undirected edge. The fraction of edges joining nodes of the same class is descriptive and never enters training.

This is transductive node classification. Features and edges of all nodes are visible. Only training labels enter the loss gradient. For each split, standardise features with the training nodes' mean and population standard deviation, flooring the latter at $10^{-6}$.

## Architectures

Let $X$ contain the standardised features and $A$ be the symmetric adjacency without self-loops. The neighbour mean is $M=PX$, where $P=D^{-1}A$ has zero rows for isolated nodes. The GCN uses $S=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}$, with degrees computed after adding self-loops. All adjacency operations are sparse.

| CLI name | Input to the hidden layer |
|---|---|
| `self` | Node features, 64/0 |
| `self48` | Separate projections, 48/16 |
| `split` | Separate projections, 32/32 |
| `self16` | Separate projections, 16/48 |
| `neighbors` | Neighbour mean, 0/64 |
| `mix` | 64-unit projection of $(X+M)/2$ |
| `shuffle` | 32/32 after randomly reassigning the rows of $M$ |
| `gcn` | 64-unit projection of $SX$, followed by a second propagation at the output |
| `sage` | 32-unit projection of the concatenated pair $[X,M]$, followed by a second mean aggregation |

**Width allocation.** In a $k/(64-k)$ allocation the first $k$ rows of the weight matrix transform $X$. The remaining rows transform $M$. Concatenating the outputs gives 64 channels. All five allocations enter the analysis, including the two single-input endpoints. No width was selected using test accuracy.

**GraphSAGE-Mean.** The first layer learns a joint linear transformation of $[X,PX]$. After ReLU and dropout the output layer receives $[H,PH]$. Each hidden unit can depend on both sources. This full-neighbour implementation uses no sampling or extra embedding normalisation. It evaluates the architecture on the same transductive splits as the other classifiers.

For $C$ classes, the eight 64-unit configurations have $301 \times 64 + 65C$ trainable parameters. GraphSAGE has $601 \times 32 + 65C$. The weight counts match, and GraphSAGE has 32 fewer hidden biases.

| Model group | Roman Empire | Amazon Ratings |
|---|---:|---:|
| Eight 64-unit configurations | 20,434 | 19,589 |
| GraphSAGE-Mean | 20,402 | 19,557 |

## Training and reporting

- Cross seeds 2026, 2027 and 2028 with every split, graph and configuration. Reset the PyTorch seed before creating each model. Matching shapes start from the same weights. Shuffle uses a separate generator seeded 10,000 higher and one fixed permutation per run.
- Use full-batch Adam for 80 epochs at learning rate 0.01 with weight decay 0.0005, cross-entropy, ReLU and dropout 0.4. The one-hop features are cached. Two-hop models propagate over all nodes before applying the training mask.
- Every fifth epoch, evaluate validation cross-entropy with dropout disabled. Restore the earliest checkpoint with the lowest loss, then evaluate test accuracy and macro F1. Each CSV score is a fraction.
- Average the three seeds within each split. Report the mean and sample standard deviation of the ten split means. Seed SD is the mean of ten within-split sample standard deviations. Compare models using paired differences computed before rounding.
- The ten splits overlap. The two datasets also differ in task, degree distribution and class count. This design cannot isolate the causal effect of heterophily or predict performance on unseen graphs.

## Reproduction

The [benchmark run](https://github.com/intilati/node-classification-heterophily/actions/runs/52128675452) uses Python 3.12, PyTorch 2.7.1+cpu, NumPy 2.3.5 and one CPU thread per job. Each job writes 54 measurements to its summary. Floating-point results may vary by CPU and library version.

From the repository root, after installing the [dependencies](../README.md), use a fresh output directory.

```bash
python study.py --datasets roman_empire amazon_ratings --splits 0 1 2 3 4 5 6 7 8 9 \
  --models self gcn mix split shuffle sage self48 self16 neighbors \
  --seeds 2026 2027 2028 --threads 1 --output full_runs
python summarize.py full_runs
```

Each filename includes the dataset, split, model, seed and epoch count. Repeating the same settings overwrites that run. To check the published [summary](../results/summary.md) and chart against the saved [measurements](../results/runs.csv), run `python build_results.py --check`. To deliberately rebuild those files and the combined CSV from a full rerun, use `python build_results.py --source full_runs`.

The [one-page report](../results/report.pdf) has an editable [LaTeX source](report.tex). From the repository root, compile with `pdflatex -output-directory=results docs/report.tex`. The tests compare each table entry in the source with the CSV.

### Cross-machine check

The [local replication](../results/replication/seed2026.csv) repeats seed 2026 for every model and split on a second CPU environment using the same package versions and one thread. Across 180 matched pairs the mean absolute accuracy difference was 0.034 percentage points, with a maximum of 0.555. Four pairs selected different checkpoints. The 32/32 advantage over averaging for this seed was +8.05 points on GitHub and +7.99 locally on Roman Empire, and +0.12 and +0.09 respectively on Amazon Ratings. The published tables use only the GitHub runs.

### Previous experiment

The original 100-run experiment used five models and seed 2026 plus the split ID. Its [pilot](../results/archive/pilot.csv) and [follow-up](../results/archive/followup.csv) are archived separately. The original [protocol](https://github.com/intilati/node-classification-heterophily/blob/1bc9ab49a216d721e137cc9ed514b7fad7df0fdd/docs/protocol.md) records the thread settings and run history.
