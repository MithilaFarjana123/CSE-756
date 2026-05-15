"""Plotting helpers used to generate figures for the paper.

All figures save as PDF (for LaTeX inclusion) and PNG (for quick viewing).
Style is intentionally minimal: small fonts, no chartjunk, IEEE-friendly.
"""
from pathlib import Path
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
import torch


# IEEE-friendly defaults
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    """Save figure as both PDF (for LaTeX) and PNG (for preview)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")


def plot_training_curves(history: List[dict], out_dir: Path,
                         name: str = "training_curves") -> None:
    """Plot ELBO, reconstruction loss, and KL over training epochs."""
    epochs = [h["epoch"] for h in history]
    train_elbo = [-h["train_neg_elbo"] for h in history]
    test_elbo = [-h["test_neg_elbo"] for h in history]
    recon = [h["train_recon"] for h in history]
    kl = [h["train_kl"] for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(9, 2.6))

    axes[0].plot(epochs, train_elbo, label="Train")
    axes[0].plot(epochs, test_elbo, label="Test", linestyle="--")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("ELBO (nats / sample)")
    axes[0].set_title("(a) Evidence Lower Bound")
    axes[0].legend(frameon=False)

    axes[1].plot(epochs, recon, color="C2")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Reconstruction loss")
    axes[1].set_title("(b) Reconstruction term")

    axes[2].plot(epochs, kl, color="C3")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("KL divergence")
    axes[2].set_title("(c) KL$(q\\,\\Vert\\,p)$")

    save_fig(fig, out_dir, name)
    plt.close(fig)


def plot_reconstructions(originals: torch.Tensor, recons: torch.Tensor,
                         out_dir: Path,
                         name: str = "reconstructions",
                         n: int = 8) -> None:
    """Side-by-side: original digits (top row) and reconstructions (bottom)."""
    originals = originals[:n].cpu().view(-1, 28, 28).numpy()
    recons = recons[:n].cpu().view(-1, 28, 28).numpy()

    fig, axes = plt.subplots(2, n, figsize=(n * 0.9, 2.0))
    for i in range(n):
        axes[0, i].imshow(originals[i], cmap="gray")
        axes[0, i].axis("off")
        axes[1, i].imshow(recons[i], cmap="gray")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Input", rotation=0, labelpad=22, ha="right")
    axes[1, 0].set_ylabel("Recon", rotation=0, labelpad=22, ha="right")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save_fig(fig, out_dir, name)
    plt.close(fig)


def plot_samples(samples: torch.Tensor, out_dir: Path,
                 name: str = "samples", grid: int = 8) -> None:
    """Plot a grid x grid set of prior samples."""
    samples = samples[:grid * grid].cpu().view(-1, 28, 28).numpy()
    fig, axes = plt.subplots(grid, grid, figsize=(grid * 0.7, grid * 0.7))
    for i, ax in enumerate(axes.flatten()):
        ax.imshow(samples[i], cmap="gray")
        ax.axis("off")
    fig.subplots_adjust(wspace=0.05, hspace=0.05)
    save_fig(fig, out_dir, name)
    plt.close(fig)


def plot_scaling(ns: Sequence[int], vae_times: Sequence[float],
                 gibbs_times: Sequence[float], out_dir: Path,
                 name: str = "scaling") -> None:
    """Plot wall-clock vs N for amortized VAE vs Gibbs baseline on log-log axes.

    Adds reference O(N) and O(N^2) lines.
    """
    ns = np.asarray(ns, dtype=float)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.loglog(ns, vae_times, "o-", label="VAE (amortized)")
    ax.loglog(ns, gibbs_times, "s-", label="Gibbs (PPCA)")

    # Reference slopes anchored at the smallest N
    c1 = vae_times[0] / ns[0]
    c2 = gibbs_times[0] / (ns[0] ** 2)
    ax.loglog(ns, c1 * ns, "k:", linewidth=0.8, label=r"$O(N)$ reference")
    ax.loglog(ns, c2 * ns ** 2, "k--", linewidth=0.8,
              label=r"$O(N^2)$ reference")

    ax.set_xlabel("Training set size $N$")
    ax.set_ylabel("Wall-clock time (s)")
    ax.legend(frameon=False)
    save_fig(fig, out_dir, name)
    plt.close(fig)


def plot_tsne_latents(z: np.ndarray, labels: np.ndarray, out_dir: Path,
                      name: str = "tsne_latents") -> None:
    """Scatter t-SNE projection of latent codes, colored by digit class."""
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    scatter = ax.scatter(z[:, 0], z[:, 1], c=labels, cmap="tab10",
                         s=4, alpha=0.7)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    legend = ax.legend(*scatter.legend_elements(), title="Digit",
                       frameon=False, fontsize=7, loc="best",
                       ncol=2)
    ax.add_artist(legend)
    save_fig(fig, out_dir, name)
    plt.close(fig)
