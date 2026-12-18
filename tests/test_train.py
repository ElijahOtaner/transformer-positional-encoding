import csv
import json
import pytest

from src.train import lr_at, run, load_cfg
from src.model import MECHANISMS


def _cfg(mech, seed, out):
    return dict(mechanism=mech, seed=seed, steps=20, lr=1e-3, batch=8, warmup=10, wd=0.01,
                clip=1.0, T=256, d_train=128, log_every=10, val_n=20, final_n=40,
                device="cpu", out=str(out))


def test_lr_schedule():
    lr, wu = 1e-3, 500
    assert lr_at(0, lr, wu) == pytest.approx(lr / wu)
    assert lr_at(249, lr, wu) == pytest.approx(lr * 250 / wu)
    assert lr_at(499, lr, wu) == pytest.approx(lr)
    assert lr_at(500, lr, wu) == pytest.approx(lr)
    assert lr_at(15_000, lr, wu) == pytest.approx(lr)


def test_lr_must_be_set(tmp_path):
    cfg = _cfg("rope", 0, tmp_path)
    cfg["lr"] = None
    with pytest.raises(ValueError):
        run(cfg)


@pytest.mark.parametrize("mech", MECHANISMS)
def test_smoke_run_writes_outputs(mech, tmp_path):
    res = run(_cfg(mech, 0, tmp_path))
    for name in ("config.json", "log.csv", "final.json", "final.pt"):
        assert (tmp_path / name).exists()
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert [int(r["step"]) for r in rows] == [10, 20]
    assert all(float(r["loss"]) > 0 for r in rows)
    fin = json.load(open(tmp_path / "final.json"))
    assert set(fin["final_A"]) == {"8", "16", "32"}
    assert fin["passed_failure_rule"] == res["passed_failure_rule"]
    assert res["params"] == (470_945 if mech == "learned" else 438_177)


def test_same_seed_means_same_data_stream_across_mechanisms(tmp_path):
    """Control check: for the same seed, every mechanism trains on identical data."""
    sums = {}
    for mech in ("rope", "alibi"):
        run(_cfg(mech, 3, tmp_path / mech))
        sums[mech] = [r["data_checksum"] for r in csv.DictReader(open(tmp_path / mech / "log.csv"))]
    assert sums["rope"] == sums["alibi"]
    run(_cfg("rope", 4, tmp_path / "other"))
    other = [r["data_checksum"] for r in csv.DictReader(open(tmp_path / "other" / "log.csv"))]
    assert other != sums["rope"]


# ---- exploratory fixed-d_max option

def test_dmax_fixed_is_logged_and_parsed_from_the_command_line(tmp_path):
    cfg = _cfg("rope", 0, tmp_path)
    cfg["dmax_fixed"] = 16
    run(cfg)
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert [int(r["dmax"]) for r in rows] == [16, 16]
    assert load_cfg(["--mechanism", "rope", "--seed", "1", "--dmax_fixed", "32"])["dmax_fixed"] == 32
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("dmax_fixed") is None   # default: off


def test_n_max_is_parsed_and_off_by_default():
    assert load_cfg(["--mechanism", "rope", "--seed", "1", "--n_max", "8"])["n_max"] == 8
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("n_max") is None


def test_n_max_changes_the_training_data(tmp_path):
    base = _cfg("rope", 0, tmp_path / "a")
    small = _cfg("rope", 0, tmp_path / "b")
    small["n_max"] = 8
    run(base)
    run(small)
    sa = [r["data_checksum"] for r in csv.DictReader(open(tmp_path / "a" / "log.csv"))]
    sb = [r["data_checksum"] for r in csv.DictReader(open(tmp_path / "b" / "log.csv"))]
    assert sa != sb                                               # the option really reaches the batches


# ---- exploratory depth option

def test_n_layers_is_off_by_default_and_parsed():
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("n_layers") is None
    assert load_cfg(["--mechanism", "nope", "--seed", "1", "--n_layers", "3"])["n_layers"] == 3


def test_n_layers_builds_a_deeper_model(tmp_path):
    """One extra pre-LN block = 198,272 parameters (qkv 49,536 + out 16,512 + FFN 131,712 + two LNs 512)."""
    cfg = _cfg("rope", 0, tmp_path)
    cfg["n_layers"] = 3
    res = run(cfg)
    assert res["params"] == 438_177 + 198_272
    import torch
    sd = torch.load(tmp_path / "final.pt")
    assert any(k.startswith("blocks.2.") for k in sd) and not any(k.startswith("blocks.3.") for k in sd)


# ---- exploratory ramp-length option

def test_ramp_steps_is_off_by_default_and_parsed():
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("ramp_steps") is None
    assert load_cfg(["--mechanism", "rope", "--seed", "1", "--ramp_steps", "9000"])["ramp_steps"] == 9000


def test_ramp_steps_keeps_the_30k_ramp_in_a_longer_run():
    from src.data import curriculum_dmax
    for step in (0, 1000, 4500, 8999, 9000, 50_000):
        assert curriculum_dmax(step, 90_000, ramp_steps=9000) == curriculum_dmax(min(step, 29_999), 30_000)
    assert curriculum_dmax(9000, 90_000) < 128                     # without the option the ramp stretches to 27,000
    assert curriculum_dmax(9000, 90_000, ramp_steps=9000) == 128


def test_ramp_steps_reaches_the_logged_dmax(tmp_path):
    cfg = _cfg("rope", 0, tmp_path)
    cfg["ramp_steps"] = 15                                         # default would be 0.3 * 20 = 6 steps
    run(cfg)
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert [int(r["dmax"]) for r in rows] == [round(16 + 9 / 15 * 112), 128]   # row 10 logs step index 9


# ---- exploratory checkpoint option

def test_ckpt_every_saves_checkpoints_and_is_off_by_default(tmp_path):
    import torch
    run(_cfg("rope", 0, tmp_path / "off"))
    assert not (tmp_path / "off" / "ckpt").exists()
    cfg = _cfg("alibi", 0, tmp_path / "on")
    cfg["ckpt_every"] = 10
    run(cfg)
    files = sorted(p.name for p in (tmp_path / "on" / "ckpt").iterdir())
    assert files == ["step10.pt", "step20.pt"]
    last = torch.load(tmp_path / "on" / "ckpt" / "step20.pt")
    final = torch.load(tmp_path / "on" / "final.pt")
    assert all(torch.equal(last[k], final[k]) for k in final)              # the step-20 checkpoint is the final model
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("ckpt_every") is None


# ---- exploratory resume option (Colab runs can be interrupted)

def _rows(path):
    return [{k: v for k, v in r.items() if k != "sec_per_step"} for r in csv.DictReader(open(path))]


def test_resume_is_off_by_default(tmp_path):
    run(_cfg("alibi", 0, tmp_path))
    assert not (tmp_path / "state.pt").exists()
    assert load_cfg(["--mechanism", "rope", "--seed", "1"]).get("resume") is None
    assert load_cfg(["--mechanism", "rope", "--seed", "1", "--resume"])["resume"] is True


def test_interrupted_and_resumed_run_equals_uninterrupted_run(tmp_path, monkeypatch):
    """Kill a run mid-way (after the step-10 state save, before step 20), resume it, and compare to a clean run:
    same log rows, same final weights, same final accuracies."""
    import torch
    import src.train as tr

    def cfg(out):
        c = _cfg("alibi", 5, out)
        c.update(log_every=5, resume=True, ckpt_every=5)
        return c

    clean = run(cfg(tmp_path / "clean"))

    real = tr.training_batch
    def crashing(step, *a, **k):
        if step == 12:
            raise KeyboardInterrupt("simulated disconnect")
        return real(step, *a, **k)
    monkeypatch.setattr(tr, "training_batch", crashing)
    with pytest.raises(KeyboardInterrupt):
        run(cfg(tmp_path / "cut"))
    assert torch.load(tmp_path / "cut" / "state.pt", weights_only=False)["step"] == 10
    monkeypatch.setattr(tr, "training_batch", real)
    resumed = run(cfg(tmp_path / "cut"))

    assert _rows(tmp_path / "cut" / "log.csv") == _rows(tmp_path / "clean" / "log.csv")
    a, b = torch.load(tmp_path / "clean" / "final.pt"), torch.load(tmp_path / "cut" / "final.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert resumed["final_A"] == clean["final_A"]
    assert (tmp_path / "cut" / "resumes.txt").read_text() == "resumed at step 10 on cpu\n"
