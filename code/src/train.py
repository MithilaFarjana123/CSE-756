"""Train the VAE on MNIST.

Run from the `code/` directory:
    python -m src.train --epochs 30 --out-dir results/vae_full
    python -m src.train --subset-size 5000 --epochs 30 \\
                       --out-dir results/scaling/vae_n5000

History (per-epoch ELBO, KL, reconstruction loss, wall-clock) is saved
as JSON for downstream plotting.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.optim as optim

from src.data import flatten, get_mnist_loaders
from src.model import VAE, elbo_loss


def train_epoch(model: VAE, loader, optimizer, device):
    model.train()
    total_loss = total_recon = total_kl = 0.0
    n = 0
    for x, _ in loader:
        x = flatten(x).to(device)
        optimizer.zero_grad()
        logits, mu, logvar = model(x)
        loss, recon, kl = elbo_loss(logits, x, mu, logvar)
        loss.backward()
        optimizer.step()
        bs = x.size(0)
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        n += bs
    return total_loss / n, total_recon / n, total_kl / n


@torch.no_grad()
def eval_epoch(model: VAE, loader, device):
    model.eval()
    total_loss = total_recon = total_kl = 0.0
    n = 0
    for x, _ in loader:
        x = flatten(x).to(device)
        logits, mu, logvar = model(x)
        loss, recon, kl = elbo_loss(logits, x, mu, logvar)
        bs = x.size(0)
        total_loss += loss.item()
        total_recon += recon.item()
        total_kl += kl.item()
        n += bs
    return total_loss / n, total_recon / n, total_kl / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent-dim", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=400)
    parser.add_argument("--subset-size", type=int, default=None,
                        help="Train on a random subset of this size "
                             "(for scaling experiments)")
    parser.add_argument("--out-dir", type=str, default="results/vae_full")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, test_loader = get_mnist_loaders(
        batch_size=args.batch_size, subset_size=args.subset_size, seed=args.seed
    )

    model = VAE(latent_dim=args.latent_dim,
                hidden_dim=args.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    history = []
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_recon, tr_kl = train_epoch(
            model, train_loader, optimizer, device)
        te_loss, te_recon, te_kl = eval_epoch(model, test_loader, device)
        dt = time.time() - t0
        print(
            f"Epoch {epoch:3d} | "
            f"train ELBO {-tr_loss:.2f} (recon {tr_recon:.2f}, KL {tr_kl:.2f}) "
            f"| test ELBO {-te_loss:.2f} | {dt:.1f}s"
        )
        history.append({
            "epoch": epoch,
            "train_neg_elbo": tr_loss,
            "train_recon": tr_recon,
            "train_kl": tr_kl,
            "test_neg_elbo": te_loss,
            "test_recon": te_recon,
            "test_kl": te_kl,
            "epoch_time_s": dt,
        })

    total_time = time.time() - t_start
    torch.save(model.state_dict(), out / "vae.pt")
    with open(out / "history.json", "w") as f:
        json.dump({
            "config": vars(args),
            "history": history,
            "total_time_s": total_time,
        }, f, indent=2)
    print(f"Saved to {out}. Total time: {total_time:.1f}s")


if __name__ == "__main__":
    main()
