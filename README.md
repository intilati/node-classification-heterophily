# When do neighbours help?

A controlled comparison of averaging and separate node and neighbour projections in PyTorch. The two graphs are Roman Empire and Amazon Ratings from [Platonov et al.](https://arxiv.org/abs/2302.11640).

The experiment uses 64 hidden units in every model. For each official split, choose the checkpoint on validation cross-entropy and measure test accuracy and macro F1. The primary comparison is the paired difference in test accuracy between separate projections and early averaging.
