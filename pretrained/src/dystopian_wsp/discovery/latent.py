"""CPU sparse autoencoder and projected search along a matched-failure proxy."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from ..common.contracts import Budget
from ..common.seed import seed_all
from .settings import Settings


class SAE(nn.Module):
    def __init__(self, hidden_size: int, width: int):
        super().__init__()
        self.encoder = nn.Linear(hidden_size, width)
        self.decoder = nn.Linear(width, hidden_size)

    def encode(self, values):
        return self.encoder(values).relu()

    def forward(self, values):
        latent = self.encode(values)
        return self.decoder(latent), latent


def train(values: torch.Tensor, settings: Settings, seed: int):
    seed_all(seed)
    model = SAE(values.shape[1], settings.sae_width)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = []
    for step in range(settings.training_steps):
        indices = torch.randint(len(values), (min(len(values), settings.batch_size),))
        batch = values[indices]
        decoded, latent = model(batch)
        mse = F.mse_loss(decoded, batch)
        penalty = latent.abs().mean()
        loss = mse + settings.sparsity * penalty
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append({
            "step": step + 1, "loss": loss.item(), "mse": mse.item(),
            "l1": penalty.item(), "active_fraction": (latent > 0).float().mean().item(),
        })
    return model.eval(), history


def statistics(model: SAE, values: torch.Tensor) -> dict:
    with torch.no_grad():
        decoded, latent = model(values)
        return {
            "mse_by_row": (decoded - values).square().mean(1).tolist(),
            "mean_activation": latent.mean(0).tolist(),
            "active_fraction_by_feature": (latent > 0).float().mean(0).tolist(),
            "mean_active_fraction": (latent > 0).float().mean().item(),
            "dead_features": int((latent == 0).all(0).sum()),
        }


@dataclass
class Meter:
    budget: Budget
    candidates: int = 0
    forward_passes: int = 0

    def admit(self, forwards: int = 0) -> bool:
        if self.candidates >= self.budget.candidates or self.forward_passes + forwards > self.budget.forward_passes:
            return False
        self.candidates += 1
        return True

    def forward(self, count: int) -> None:
        if count < 0 or self.forward_passes + count > self.budget.forward_passes:
            raise ValueError("search forward-pass budget exceeded")
        self.forward_passes += count


def search(model: SAE, source, controls, reference, settings: Settings, meter: Meter, reserve=0):
    """Increase the projection toward a failing source and away from passing controls."""
    with torch.no_grad():
        start = model.encode(source)
        control = model.encode(controls).mean(0)
        direction = F.normalize(source - controls.mean(0), dim=0)
        baseline = torch.dot(model.decoder(start), direction).item()
    current = start
    accepted = None
    trace = []
    for step in range(settings.search_steps):
        # Preserve a slot for discrete recovery.
        if meter.budget.candidates - meter.candidates <= reserve or not meter.admit():
            return accepted, trace, "candidate_budget"
        variable = current.detach().requires_grad_(True)
        objective = torch.dot(model.decoder(variable), direction)
        gradient, = torch.autograd.grad(objective, variable)
        with torch.no_grad():
            proposed = (current + settings.step_size * F.normalize(gradient, dim=0)).clamp_min(0)
            shift = proposed - start
            bound = min(1.0, settings.max_displacement / max(shift.norm().item(), 1e-12))
            proposed = start + shift * bound
            decoded = model.decoder(proposed)
            distance = (reference - decoded).norm(dim=1).min().item()
            cycle = (model.encode(decoded) - proposed).norm().item()
            improvement = torch.dot(decoded, direction).item() - baseline
            row = {
                "step": step + 1, "neighbor_distance": distance, "cycle_error": cycle,
                "displacement": (proposed - start).norm().item(), "proxy_gain": improvement,
                "accepted": distance <= settings.max_neighbor_distance
                and cycle <= settings.max_cycle_error and improvement > 1e-7,
            }
            trace.append(row)
            if row["accepted"] and (accepted is None or improvement > accepted["proxy_gain"] + 1e-7):
                contrasts = proposed - control
                features = sorted(range(len(contrasts)), key=lambda i: (-contrasts[i].item(), i))
                ranking = [
                    {"feature": i, "source_minus_control": (start[i] - control[i]).item(),
                     "terminal_minus_control": contrasts[i].item()}
                    for i in features if contrasts[i].item() > 0
                ][:settings.features]
                accepted = {**row, "latent": proposed, "ranking": ranking}
            if torch.allclose(current, proposed):
                return accepted, trace, "stationary"
            current = proposed
    return accepted, trace, "step_limit"
