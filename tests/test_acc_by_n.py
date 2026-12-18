import pytest

from scripts.acc_by_n import acc_by_n, NS, DS
from src.eval import accuracy_at, TEST_SEED
from src.model import TinyLM
from src.train import run


def test_acc_by_n_matches_accuracy_at_and_is_deterministic(tmp_path, capsys):
    cfg = dict(mechanism="rope", seed=0, steps=20, lr=1e-3, batch=8, warmup=10, wd=0.01,
               clip=1.0, T=256, d_train=128, log_every=10, val_n=20, final_n=40,
               device="cpu", out=str(tmp_path))
    run(cfg)
    t1 = acc_by_n(tmp_path, N=40, device="cpu")
    t2 = acc_by_n(tmp_path, N=40, device="cpu")
    assert set(t1) == {(n, d) for n in NS for d in DS}             # 5 n values x 3 distances
    assert t1 == t2                                                # fixed test seed: repeatable
    assert all(0.0 <= v <= 1.0 for v in t1.values())
    # one cell must equal the standard evaluation of the same saved weights
    import torch
    model = TinyLM("rope")
    model.load_state_dict(torch.load(tmp_path / "final.pt", map_location="cpu"))
    assert t1[(8, 32)] == accuracy_at(model, 32, 8, 256, 40, TEST_SEED, torch.device("cpu"))
