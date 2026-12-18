"""Experiment 3:  ALiBi in block 1, a same-size bias with scrambled distances in block 2 (`alibi_b1_perm2`)."""
import csv
import json

import pytest
import torch

from scripts.experiment3_analysis import fisher, verdict, load, report
from scripts.experiment3_init_check import build, same_init, recent_share, zero_bias_distance, last_row_entropy
from scripts.experiment3_runner import ARM, batches
from scripts.experiment2_runner import SEEDS, run_dir
from src.attention import alibi_bias, permuted_bias
from src.model import TinyLM, PERM_SEED_OFFSET
from src.train import run

T = 256


# ---------- the bias ----------
def test_identity_permutation_is_exactly_alibi():
    slopes = TinyLM("alibi").slopes
    ident = torch.arange(T).repeat(4, 1)
    for t in (5, 40, 256):
        assert torch.equal(permuted_bias(t, slopes, ident), alibi_bias(t, slopes))


def test_last_row_has_alibis_values_in_a_different_order():
    m = build(ARM, 300)
    _, (b1, b2) = m.position_terms(T, "cpu")
    ref = alibi_bias(T, m.slopes)
    assert torch.equal(b1, ref)                                               # block 1 is real ALiBi
    assert torch.equal(b2[:, -1].sort(-1).values, ref[:, -1].sort(-1).values)  # same multiset in the last row
    assert not torch.equal(b2[:, -1], ref[:, -1])                             # but not the same assignment


def test_bias_is_causal():
    b = build(ARM, 301).position_terms(T, "cpu")[1][1]
    upper = torch.ones(T, T, dtype=torch.bool).triu(1)
    assert torch.isinf(b[:, upper]).all() and torch.isfinite(b[:, ~upper]).all()


def test_future_tokens_do_not_change_earlier_logits():
    m = build(ARM, 302)
    x = torch.randint(0, 161, (2, T))
    y = x.clone()
    y[:, 200:] = torch.randint(0, 161, (2, T - 200))
    with torch.no_grad():
        assert torch.allclose(m(x)[:, :200], m(y)[:, :200], atol=1e-5)


# ---------- the permutation ----------
def test_permutation_rows_are_permutations_fixed_by_seed():
    a, b, c = build(ARM, 300), build(ARM, 300), build(ARM, 301)
    assert torch.equal(a.perm, b.perm) and not torch.equal(a.perm, c.perm)
    for row in a.perm:
        assert torch.equal(row.sort().values, torch.arange(T))
    assert len({tuple(r.tolist()) for r in a.perm}) == 4                      # one draw per head


def test_same_initial_weights_and_rng_as_alibi():
    """The pairing with v2: the permutation must not consume the global RNG."""
    for s in (300, 307):
        torch.manual_seed(s); a = TinyLM("alibi"); after_a = torch.rand(3)
        torch.manual_seed(s); p = TinyLM(ARM, perm_seed=PERM_SEED_OFFSET + s); after_p = torch.rand(3)
        assert same_init(a, p) and torch.equal(after_a, after_p)


def test_perm_is_in_the_checkpoint():
    a, b = build(ARM, 300), build(ARM, 305)
    b.load_state_dict(a.state_dict())
    assert torch.equal(a.perm, b.perm)


def test_guards():
    with pytest.raises(ValueError):
        TinyLM(ARM)                                     # no perm_seed
    with pytest.raises(ValueError):
        build(ARM, 300)(torch.zeros(1, 257, dtype=torch.long))


# ---------- training integration ----------
def _cfg(mech, out):
    return dict(mechanism=mech, seed=300, steps=10, lr=1e-3, batch=4, warmup=5, wd=0.01, clip=1.0, T=256,
                d_train=128, log_every=10, val_n=8, final_n=8, device="cpu", out=str(out))


def test_train_writes_perm_and_shares_data_with_alibi(tmp_path):
    run(_cfg(ARM, tmp_path / "p"))
    run(_cfg("alibi", tmp_path / "a"))
    saved = json.loads((tmp_path / "p" / "perm.json").read_text())
    assert saved["perm_seed"] == 70_300 and saved["perm"] == build(ARM, 300).perm.tolist()
    assert not (tmp_path / "a" / "perm.json").exists()
    chk = lambda d: [r["data_checksum"] for r in csv.DictReader(open(tmp_path / d / "log.csv"))]
    assert chk("p") == chk("a")


# ---------- init check helpers ----------
def test_recent_share_and_zero_distance():
    slopes = TinyLM("alibi").slopes
    alibi_last = alibi_bias(T, slopes)[:, -1]
    share = recent_share(alibi_last)
    assert share[0].item() == pytest.approx(1 - torch.exp(torch.tensor(-4.0)).item(), abs=0.002)  # 1 - e^{-16/4}
    perm = torch.arange(T).repeat(4, 1)
    perm[0] = perm[0].roll(7)                            # perm[0, 7] = 0
    assert zero_bias_distance(perm).tolist() == [7, 0, 0, 0]


def test_entropy_is_close_at_init():
    x = torch.randint(0, 161, (8, T))
    dH = (last_row_entropy(build("alibi", 303), x) - last_row_entropy(build(ARM, 303), x)).abs().max()
    assert dH < 0.02


# ---------- runner and analysis ----------
def test_runner_batches_skip_finished(tmp_path):
    assert batches(tmp_path, 3) == [[300, 301, 302], [303, 304, 305], [306, 307]]
    d = run_dir(tmp_path, ARM, 301); d.mkdir(); (d / "final.json").write_text("{}")
    assert batches(tmp_path, 3)[0] == [300, 302, 303]


@pytest.mark.parametrize("k,p", [(0, 0.0014), (1, 0.0101), (2, 0.0406), (3, 0.1189), (4, 0.2821), (5, 0.5692)])
def test_fisher_table(k, p):
    assert fisher(7, k) == pytest.approx(p, abs=1e-4)


def test_verdicts():
    assert [verdict(7, k).split(":")[0] for k in range(9)] == \
        ["STRUCTURE NEEDED"] * 3 + ["INCONCLUSIVE"] * 2 + ["SUFFICIENT"] * 4
    assert verdict(5, 2) == "INCONCLUSIVE"               # p = 0.315: a low count alone is not enough


def _fake(root, mech, esc_seeds, chk_off=0):
    for s in SEEDS:
        d = run_dir(root, mech, s); d.mkdir(parents=True)
        v = 0.95 if s in esc_seeds else 0.3
        (d / "log.csv").write_text("step,data_checksum,A8,A16,A32\n" +
                                   "".join(f"{st},{s + chk_off},1.0,{v},{v}\n" for st in (29_750, 30_000)))
        (d / "final.json").write_text(json.dumps({"steps": 30_000, "device": "cuda", "gpu": "Tesla T4",
                                                  "passed_failure_rule": v > 0.9, "min_short_A": v}))


def test_report_end_to_end(tmp_path):
    _fake(tmp_path / "v2", "alibi", SEEDS[:7]); _fake(tmp_path / "v2", "alibi_b1", ())
    _fake(tmp_path / "v3", ARM, (300,))
    text = report(load(tmp_path / "v3", tmp_path / "v2"))
    assert "B12 7/8 vs B1+P2 1/8" in text and "STRUCTURE NEEDED" in text and "DIFFERS" not in text
