# Scalable Inference in Deep PGMs via SGVB

Implementation accompanying the paper *Scalable Inference in Deep Probabilistic Graphical Models via Stochastic Gradient Variational Bayes* (CSE 756, Probabilistic Graphical Models).

This repository implements a Variational Autoencoder (VAE) for MNIST and benchmarks it against a Gibbs-sampling baseline on probabilistic PCA, demonstrating the *O(N)*-vs-*O(N²)* scaling argument that motivates amortized variational inference.

## Repository layout

```
vae-scalable-pgm/
├── paper/                              IEEE conference paper
│   ├── main.tex
│   ├── references.bib
│   ├── figures/                        Five PNGs used by main.tex
│   ├── presentation/                   Final project deck (.pptx + .pdf)
│   └── OVERLEAF_README.md              How to import paper/ into Overleaf
│
├── code/                               Everything runnable
│   ├── src/                            Python package
│   │   ├── model.py                    VAE: encoder, decoder, ELBO loss
│   │   ├── data.py                     MNIST loaders (with subset support)
│   │   ├── train.py                    Training loop with history logging
│   │   ├── baseline_gibbs.py           PPCA Gibbs sampler (planned, day 2)
│   │   ├── scaling.py                  Scaling experiment runner (planned, day 2)
│   │   ├── evaluate.py                 t-SNE / reconstruction / sample figures (planned)
│   │   ├── anomaly.py                  Anomaly detection demo (planned)
│   │   ├── imputation.py               Missing-data imputation demo (planned)
│   │   └── utils.py                    IEEE-styled plotting helpers
│   ├── scripts/                        Bash runners for each experiment
│   ├── results/                        Run outputs (gitignored)
│   └── requirements.txt
│
├── README.md
├── LICENSE
└── .gitignore
```

## Setup

```bash
cd code
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GPU is optional but recommended. The full pipeline runs on CPU in roughly 30 minutes; on a Colab T4 GPU, under 5 minutes.

## Reproducing the paper

All commands are run from inside the `code/` directory.

### 1. Train the headline VAE
```bash
python -m src.train --epochs 30 --out-dir results/vae_full
```
Produces `code/results/vae_full/vae.pt` and `history.json`.

### 2. Scaling experiment (VAE vs. Gibbs PPCA)
```bash
bash scripts/run_scaling.sh
```
Trains the VAE and the Gibbs baseline on subsets of size 1k / 5k / 10k / 30k / 60k, records wall-clock time, and writes `paper/figures/scaling.png`.

### 3. Latent-space evaluation
```bash
python -m src.evaluate --model results/vae_full/vae.pt
```
Produces:
- `paper/figures/training_curves.png`
- `paper/figures/reconstructions.png`
- `paper/figures/samples.png`
- `paper/figures/tsne_latents.png`

### 4. Application demos
```bash
python -m src.anomaly    --model results/vae_full/vae.pt
python -m src.imputation --model results/vae_full/vae.pt
```

### 5. Build the paper
```bash
cd ../paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Or just import `paper/` into Overleaf — see `paper/OVERLEAF_README.md`.

## Method, in one paragraph

A Gaussian VAE places a standard-normal prior over latents `z` and a Bernoulli likelihood over binarized MNIST pixels. The intractable posterior `p(z|x)` is approximated by an *amortized* variational distribution `q_phi(z|x) = N(mu_phi(x), diag sigma_phi(x)^2)` parameterized by an encoder network. Training maximizes the Evidence Lower Bound (ELBO) — reconstruction log-likelihood minus the KL divergence to the prior — by stochastic gradient descent. The *reparameterization trick* writes `z = mu + sigma * eps`, `eps ~ N(0, I)`, so gradients flow through the sampling step. Inference reduces to a single forward pass through the encoder regardless of dataset size, giving training cost approximately linear in `N` — versus the super-linear cost of per-datapoint MCMC.

## Reference

Kingma, D. P. and Welling, M. *Auto-Encoding Variational Bayes*, ICLR 2014.

## License

MIT.
