"""A small sparse autoencoder (SAE) on residual states at layer l.

Used for: candidate feature set F (which features the latent edit attenuates or boosts),
control C3 (shuffled features), the SAE-error plausibility signal, and A_feat in
localization Stage A. Standard ReLU SAE with an L1 penalty and unit-norm decoder rows.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class SAE(nn.Module):
    def __init__(self, d: int, m: int):
        super().__init__()
        self.W_enc = nn.Parameter(torch.randn(d, m) * 0.05)
        self.b_enc = nn.Parameter(torch.zeros(m))
        self.W_dec = nn.Parameter(torch.randn(m, d) * 0.05)
        self.b_dec = nn.Parameter(torch.zeros(d))

    def encode(self, h):
        return torch.relu((h - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, z):
        return z @ self.W_dec + self.b_dec

    def forward(self, h):
        z = self.encode(h)
        return self.decode(z), z

    # numpy conveniences
    def z(self, h: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.encode(torch.tensor(h, dtype=torch.float32)).numpy()

    def err(self, h: np.ndarray) -> float:
        with torch.no_grad():
            t = torch.tensor(h, dtype=torch.float32)
            return float(torch.linalg.norm(self(t)[0] - t))

    def W_dec_np(self) -> np.ndarray:
        return self.W_dec.detach().numpy()


def train_sae(H: np.ndarray, m: int = 512, l1: float = 3e-3, steps: int = 3000, bs: int = 256,
              lr: float = 2e-3, seed: int = 0):
    torch.manual_seed(seed)
    X = torch.tensor(H, dtype=torch.float32)
    sae = SAE(X.shape[1], m)
    with torch.no_grad():
        sae.b_dec.copy_(X.mean(0))
    opt = torch.optim.Adam(sae.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    scale = X.var(0).sum()
    for _ in range(steps):
        x = X[torch.randint(0, len(X), (bs,), generator=g)]
        rec, z = sae(x)
        loss = ((rec - x) ** 2).sum(1).mean() / scale + l1 * z.abs().sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            sae.W_dec.data /= sae.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
    with torch.no_grad():
        rec, z = sae(X)
        fvu = float(((rec - X) ** 2).sum() / ((X - X.mean(0)) ** 2).sum())
        l0 = float((z > 0).float().sum(1).mean())
        dead = float(((z > 0).sum(0) == 0).float().mean())
    sae.eval()
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae, {"fraction_variance_unexplained": fvu, "mean_L0": l0, "dead_fraction": dead,
                 "n_train_states": int(len(X)), "m": m, "l1": l1}
