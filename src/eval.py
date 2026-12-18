"""Evaluation helpers. (Regimes, bootstrap bands, follows-edit and ablations come later.)"""
import torch

from src.data import sample_batch

TEST_SEED, VAL_SEED = 20_000, 30_000   # separate from every training seed (0, 1, 2, pilot 100)


def cell_seed(base, T, d, n):
    """Seed of one evaluation cell. It depends only on the cell, never on the model,
    so every mechanism is tested on identical sequences."""
    return base + T * 100_000 + d * 100 + n


@torch.no_grad()
def accuracy_at(model, d, n, T, N, base_seed, device, batch=250):
    """A(d): fraction of N examples whose argmax at the last position equals the true value."""
    g = torch.Generator().manual_seed(cell_seed(base_seed, T, d, n))
    x, y, _ = sample_batch(torch.full((N,), n), torch.full((N,), d), T, g)
    model.eval()
    correct = 0
    for i in range(0, N, batch):
        pred = model(x[i:i + batch].to(device))[:, -1].argmax(-1).cpu()
        correct += (pred == y[i:i + batch]).sum().item()
    return correct / N
