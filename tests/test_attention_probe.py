import pytest
import torch

from scripts.attention_probe import block_probs, attention_probs, layer_stats, probe, main
from src.attention import rope_cos_sin, alibi_bias
from src.data import VAL0, FILL0, QRY
from src.eval import accuracy_at, TEST_SEED
from src.model import TinyLM, MECHANISMS
from src.train import run


def _peaky_model(mech):
    """Random weights big enough that attention is far from uniform, so wrong scaling or masking shows."""
    torch.manual_seed(0)
    m = TinyLM(mech)
    for blk in m.blocks:
        blk.attn.qkv.weight.data.normal_(0, 0.3)
    if m.pos is not None:
        m.pos.weight.data.normal_(0, 1.0)
    return m.eval()


@pytest.mark.parametrize("mech", MECHANISMS)
def test_recomputed_attention_reproduces_the_real_forward_pass(mech):
    m = _peaky_model(mech)
    x = torch.randint(0, 161, (3, 40))
    B, T = x.shape
    # forward pass rebuilt from block_probs: if its probabilities/outputs were wrong, the logits would differ
    h = m.tok(x)
    if mech == "learned":
        h = h + m.pos(torch.arange(T))
    rope = rope_cos_sin(T, m.dh, x.device) if mech == "rope" else None
    bias = alibi_bias(T, m.slopes) if mech == "alibi" else None
    with torch.no_grad():
        for blk in m.blocks:
            h = h + block_probs(blk, h, rope, bias)[1]
            h = h + blk.ffn(blk.ln2(h))
        logits = m.head(m.ln_f(h))
        assert torch.allclose(logits, m(x), atol=1e-4)
        probs = attention_probs(m, x)
    for pr in probs:
        assert torch.allclose(pr.sum(-1), torch.ones(B, 4, T), atol=1e-5)       # rows are distributions
        assert torch.all(pr.triu(1) == 0)                                       # causal: nothing above the diagonal
        assert pr.max() > 0.9                                                   # the test model really is peaky


def _toy(T=12, p=6):
    """One sequence: pair (key, value) at 2,3; target pair at p, p+1; QRY at T-2; query key at T-1."""
    x = torch.full((1, T), FILL0)
    x[0, 2], x[0, 3] = 10, VAL0 + 5
    x[0, p], x[0, p + 1] = 20, VAL0 + 9
    x[0, T - 2], x[0, T - 1] = QRY, 20
    return x, torch.tensor([p])


def _onehot(T, targets):
    pr = torch.zeros(1, 1, T, T)
    for q, j in enumerate(targets):
        pr[0, 0, q, j] = 1.0
    return pr


def test_layer_stats_on_hand_built_attention():
    T, p = 12, 6
    x, pp = _toy(T, p)
    prev = _onehot(T, [0] + list(range(T - 1)))                 # every query looks at the previous token
    own = _onehot(T, list(range(T)))
    two = _onehot(T, [0, 1] + list(range(T - 2)))
    last = lambda j: _onehot(T, [0] * (T - 1) + [j])            # only the last row matters for block 2
    s = layer_stats(prev, last(p + 1), x, pp)                    # values sit at 3 and p+1 = 7
    assert s["prev"].item() == 2 and s["self"].item() == 0 and s["off2"].item() == 0 and s["n_val"].item() == 2
    assert s["tgt_val"].item() == 1 and s["tgt_key"].item() == 0 and s["all_val"].item() == 1
    s = layer_stats(own, last(p), x, pp)
    assert s["self"].item() == 2 and s["prev"].item() == 0 and s["tgt_key"].item() == 1 and s["tgt_val"].item() == 0
    s = layer_stats(two, last(3), x, pp)                         # last row on the OTHER value
    assert s["off2"].item() == 2 and s["tgt_val"].item() == 0 and s["all_val"].item() == 1
    s = layer_stats(prev, last(T - 2), x, pp)
    assert s["qry"].item() == 1 and s["all_val"].item() == 0
    s = layer_stats(prev, last(T - 1), x, pp)
    assert s["self_last"].item() == 1
    # uniform causal attention: mass on offset o at query q is 1/(q+1) when q >= o; value positions q = 3 and 7
    uni = torch.tril(torch.ones(T, T))
    uni = (uni / uni.sum(-1, keepdim=True))[None, None]
    s = layer_stats(uni, uni, x, pp)
    assert s["self"].item() == pytest.approx(1 / 4 + 1 / 8)
    assert s["prev"].item() == pytest.approx(1 / 4 + 1 / 8)
    assert s["off2"].item() == pytest.approx(1 / 4 + 1 / 8)
    assert s["tgt_val"].item() == pytest.approx(1 / T)


def test_probe_end_to_end(tmp_path, capsys):
    cfg = dict(mechanism="rope", seed=0, steps=20, lr=1e-3, batch=8, warmup=10, wd=0.01,
               clip=1.0, T=256, d_train=128, log_every=10, val_n=20, final_n=40,
               device="cpu", out=str(tmp_path))
    run(cfg)
    m = TinyLM("rope")
    m.load_state_dict(torch.load(tmp_path / "final.pt", map_location="cpu"))
    dev = torch.device("cpu")
    r1 = probe(m, 32, 8, 256, 20, TEST_SEED, dev, batch=7)       # batch size must not matter
    r2 = probe(m, 32, 8, 256, 20, TEST_SEED, dev, batch=20)
    assert r1["acc"] == r2["acc"] == accuracy_at(m, 32, 8, 256, 20, TEST_SEED, dev)
    for r in (r1, r2):
        assert torch.allclose(sum(r["layer1"].values()), torch.ones(4), atol=1e-5)
        s2 = r["layer2"]
        assert torch.allclose(s2["tgt_val"] + s2["tgt_key"] + s2["other_val"] + s2["qry"] + s2["self_last"]
                              + s2["other"], torch.ones(4), atol=1e-5)
        assert all(float(v.min()) >= -1e-5 for v in list(r["layer1"].values()) + list(s2.values()))
    assert all(torch.allclose(r1["layer1"][k], r2["layer1"][k], atol=1e-5) for k in r1["layer1"])
    main([str(tmp_path), "--N", "20", "--device", "cpu"])
    out = capsys.readouterr().out
    assert "Block 1" in out and "Block 2" in out and "mechanism=rope" in out


def test_sharpness_on_hand_built_attention():
    import math
    T, p = 12, 6
    x, pp = _toy(T, p)                                          # value positions: 3 and 7
    prev = _onehot(T, [0] + list(range(T - 1)))
    s = layer_stats(prev, prev, x, pp)                          # one-hot rows
    assert s["ent1"].item() == pytest.approx(0, abs=1e-6) and s["ent2"].item() == pytest.approx(0, abs=1e-6)
    assert s["max1"].item() == pytest.approx(2) and s["max2"].item() == pytest.approx(1)
    uni = torch.tril(torch.ones(T, T))
    uni = (uni / uni.sum(-1, keepdim=True))[None, None]
    s = layer_stats(uni, uni, x, pp)                            # uniform over the allowed keys
    assert s["ent1"].item() / s["n_val"].item() == pytest.approx(1.0, abs=1e-5)
    assert s["ent2"].item() == pytest.approx(1.0, abs=1e-5)
    assert s["max1"].item() / s["n_val"].item() == pytest.approx((1 / 4 + 1 / 8) / 2)
    assert s["max2"].item() == pytest.approx(1 / T)
    half = prev.clone()                                         # value rows 3 and 7: 50/50 on q-1 and q
    for q in (3, 7):
        half[0, 0, q] = 0
        half[0, 0, q, q - 1] = half[0, 0, q, q] = 0.5
    last = prev.clone()
    last[0, 0, T - 1] = 0
    last[0, 0, T - 1, 4] = last[0, 0, T - 1, 9] = 0.5           # last row: 50/50 on two positions
    s = layer_stats(half, last, x, pp)
    assert s["ent1"].item() / s["n_val"].item() == pytest.approx((math.log(2) / math.log(4) + math.log(2) / math.log(8)) / 2)
    assert s["ent2"].item() == pytest.approx(math.log(2) / math.log(T))
    assert s["max1"].item() / s["n_val"].item() == pytest.approx(0.5)
    assert s["max2"].item() == pytest.approx(0.5)
