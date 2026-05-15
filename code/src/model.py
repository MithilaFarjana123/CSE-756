"""
Variational Autoencoder for MNIST.

Implements the Gaussian VAE of Kingma & Welling (2013), "Auto-Encoding
Variational Bayes". The encoder q_phi(z|x) maps inputs to a diagonal
Gaussian over latents; the decoder p_theta(x|z) maps samples back to
Bernoulli pixel logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """Inference network q_phi(z|x).

    Outputs the mean and log-variance of a diagonal Gaussian over the
    latent space. We parameterize log-variance rather than variance for
    numerical stability and to keep the variance positive without
    constraints.
    """

    def __init__(self, input_dim: int = 784, hidden_dim: int = 400,
                 latent_dim: int = 20) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor):
        h = F.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """Generative network p_theta(x|z).

    Outputs Bernoulli logits over the input space; we use logits (rather
    than sigmoid probabilities) so we can pair with
    `binary_cross_entropy_with_logits`, which is numerically more stable.
    """

    def __init__(self, latent_dim: int = 20, hidden_dim: int = 400,
                 output_dim: int = 784) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(z))
        logits = self.fc2(h)
        return logits


class VAE(nn.Module):
    """Variational Autoencoder.

    Optimizes the Evidence Lower Bound (ELBO):
        log p(x) >= E_q[log p(x|z)] - KL(q(z|x) || p(z))
    where p(z) = N(0, I) is the standard normal prior. Inference is
    amortized: a single encoder network predicts posterior parameters
    for every input, sharing parameters across all data points.
    """

    def __init__(self, input_dim: int = 784, hidden_dim: int = 400,
                 latent_dim: int = 20) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)

    def reparameterize(self, mu: torch.Tensor,
                       logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick: z = mu + sigma * eps, eps ~ N(0,I).

        This shifts the source of randomness from the latent variable
        z itself to a parameter-free noise variable eps, which lets the
        gradient flow through mu and sigma during backprop.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        logits = self.decoder(z)
        return logits, mu, logvar

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        """Draw n samples from the model: z ~ p(z), x ~ p(x|z)."""
        z = torch.randn(n, self.latent_dim, device=device)
        logits = self.decoder(z)
        return torch.sigmoid(logits)

    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct x by encoding to the posterior mean and decoding."""
        mu, _ = self.encoder(x)
        logits = self.decoder(mu)
        return torch.sigmoid(logits)


def elbo_loss(logits: torch.Tensor, x: torch.Tensor, mu: torch.Tensor,
              logvar: torch.Tensor, reduction: str = "sum"):
    """Negative ELBO = reconstruction loss + KL divergence.

    Reconstruction: Bernoulli negative log-likelihood (BCE with logits).
    KL: closed form for diagonal Gaussian posterior vs standard normal prior:
        KL = 0.5 * sum(mu^2 + sigma^2 - log(sigma^2) - 1)

    Returns (total_loss, recon_loss, kl). Minimizing this is equivalent
    to maximizing the ELBO.
    """
    recon = F.binary_cross_entropy_with_logits(logits, x, reduction=reduction)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + kl, recon, kl
