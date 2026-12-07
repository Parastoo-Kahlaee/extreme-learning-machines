# Extreme Learning Machines

Two notebooks study how an Extreme Learning Machine (ELM) trains a single-hidden-layer network. The hidden weights are sampled and fixed, and the output weights are obtained by solving a linear system.

| Notebook | What it covers |
| --- | --- |
| [ELM and MLP in NumPy](elm-and-mlp-from-scratch.ipynb) | Implements ELM in NumPy with pseudoinverse and ridge solvers. It also implements a multilayer perceptron with forward propagation, backpropagation, and gradient updates. |
| [Fruit freshness classification](fruit-freshness-classification.ipynb) | Extracts features from fresh and rotten fruit images with pretrained MobileNetV2. It trains ELM and MLP classifiers on those features and compares accuracy, training time, and classification results. |

## Run locally

Use a Jupyter environment with NumPy for the implementation notebook. Install the additional packages for the fruit classifier and run both notebooks from the repository root. The fruit notebook fetches ImageNet weights on its first run.

```bash
python -m pip install jupyterlab numpy tensorflow scikit-learn pandas hpelm matplotlib seaborn tqdm
jupyter lab
```

Download the fruit inspection dataset and save the archive as `FRUIT-16K.zip` in the repository root. The notebook extracts the image folders under `content/data/FRUIT-16K/`. [Dataset on Mendeley Data](https://doi.org/10.17632/6ps7gtp2wg.1)

## References

- Huang, Zhu, and Siew, *Extreme learning machine: Theory and applications*. [Paper](https://doi.org/10.1016/j.neucom.2005.12.126)
- Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. [Paper](https://doi.org/10.1109/CVPR.2018.00474)
