# Experimental protocol

## Two tasks

| Graph | Node and prediction target | Nodes | Undirected edges | Same-label edges |
|---|---|---:|---:|---:|
| Roman Empire | A word and its syntactic role (18 classes) | 22,662 | 32,927 | 4.69% |
| Amazon Ratings | A product and its rating group (5 classes) | 24,492 | 93,050 | 38.04% |

The [source study](https://arxiv.org/abs/2302.11640) provides ten public train, validation and test partitions per dataset. Each input has 300 features. Label agreement is the fraction of original edges joining two nodes of the same class. This descriptive statistic uses labels only for analysis. It is never an input to the model.

## Propagation

The raw files store each undirected edge once. After checking for duplicate edges and self-loops, build a symmetric adjacency matrix $A$ and let $D$ contain its row sums on the diagonal. Standardise each feature using the training nodes only, with the population standard deviation floored at $10^{-6}$. Call the standardised matrix $X$.

The neighbourhood summary is $M=D^{-1}AX$. An isolated node has an all-zero summary. The GCN instead uses $S=\tilde D^{-1/2}(A+I)\tilde D^{-1/2}$ where $\tilde D$ is the degree matrix after adding self-loops. All graph multiplications use sparse matrices. No dense node-by-node adjacency is needed.

| CLI name | Hidden representation before ReLU |
|---|---|
| `self` | Linear projection of $X$ |
| `mix` | Linear projection of $(X+M)/2$ |
| `split` | Concatenation of 32-unit linear projections of $X$ and $M$ |
| `shuffle` | Same as split after applying a fixed random row permutation to $M$ |
| `gcn` | Linear projection of $SX$, with $S$ applied again to the output logits before the output bias |

Each classifier uses a hidden width of 64, ReLU, dropout with probability 0.4 and a linear head. With $C$ classes the trainable parameter count is $(300+1)64+(64+1)C$. That gives 20,434 parameters for Roman Empire and 19,589 for Amazon Ratings. The split layers read different rows of one weight matrix. Extra controls `self16` and `self48` change how many hidden units process the node. The `neighbors` model uses only $M$.

The cleanest one-hop comparison is `split` versus `mix`. Shuffling preserves the distribution of neighbour summaries while disrupting their pairing with the corresponding nodes. The two-layer GCN has a different receptive field, degree weighting and compute cost. It serves as a separate baseline.

## Training

This is a transductive experiment. All node features and edges are visible, but the gradient uses only training labels. Fixed one-hop features are cached. The GCN propagates scores over the entire graph before masking its loss.

- Start each model from seed `2026 + split_id`. Draw the permutation with a separate generator seeded 10,000 higher.
- Use full-batch Adam with learning rate 0.01, weight decay 0.0005 and unweighted cross-entropy.
- Train for 80 epochs. Every five epochs, measure validation cross-entropy with dropout disabled. Keep the earliest checkpoint with the lowest loss.
- Use the restored model to compute test accuracy and unweighted macro F1. Scores in CSV files are fractions. Multiply by 100 to obtain percentages.
- Subtract accuracies on matched dataset, split, seed and epoch combinations before averaging the differences. Sample deviations describe variation across runs. The splits overlap and the seed changes with the split.

## Run history

The original [pilot](../results/pilot.md) used splits 0–3. The [follow-up](../results/summary.md) kept the training settings fixed and used splits 4–9. The pilot and Roman Empire splits 4–6 ran with the initial single-file implementation. The remaining runs used the modular implementation in this repository. The refactor moved graph loading and model definitions into separate modules, added data checks and changed output filenames. Both versions use the same forward pass and training rule. The standalone notebook reproduces the pilot’s first paired comparison.

## Reproduction

The reference environment was Linux x86-64 with CPython 3.12, PyTorch 2.7.1+cpu and NumPy 2.3.5. Different library versions and thread counts can affect floating-point arithmetic. The commands preserve the thread settings used in the CPU runs.

```bash
# Original pilot
python study.py --datasets roman_empire --splits 0 1 2 3 --threads 2 --output pilot_runs
python study.py --datasets amazon_ratings --splits 0 1 2 3 --threads 1 --output pilot_runs
python summarize.py pilot_runs

# Follow-up on the remaining splits
python study.py --datasets roman_empire --splits 4 5 6 --threads 2 --output followup_runs
python study.py --datasets roman_empire --splits 7 8 9 --threads 1 --output followup_runs
python study.py --datasets amazon_ratings --splits 4 5 6 7 8 9 --threads 1 --output followup_runs
python summarize.py followup_runs
```

Each output filename includes dataset, split, model, seed and epoch budget. Repeating the same settings replaces that run. Use a new output directory after changing code or training settings. Keep dataset names, model names and test masks fixed when comparing implementations.

## Limits

The two graphs differ in degree distribution, class count, feature semantics and task. The comparison cannot isolate heterophily as the cause of the accuracy gap. One seed per partition does not separate initialisation effects from split effects. More complete follow-ups could use several seeds within each split, residual GCN baselines and a controlled change to graph structure.
