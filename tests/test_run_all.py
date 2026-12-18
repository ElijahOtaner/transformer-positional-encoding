import csv
import json
import re

import pytest

from src import run_all
from src.model import MECHANISMS

# tiny runs: the command line cannot change lr or S, so tests pass overrides directly
TINY = ["--steps", "10", "--lr", "0.0003", "--batch", "8", "--warmup", "5", "--log_every", "10",
        "--val_n", "20", "--final_n", "40", "--device", "cpu"]


def test_order_outputs_summary_and_resume(tmp_path, capsys):
    run_all.main(["--out-dir", str(tmp_path)], overrides=TINY)
    out = capsys.readouterr().out
    # seed-major order: seed 0 for all four mechanisms, then seed 1, then seed 2
    heads = re.findall(r"=== \[\d+/12\] (\w+) seed (\d)", out)
    assert heads == [(m, str(s)) for s in (0, 1, 2) for m in MECHANISMS]
    # every run saved its results, and the pilot seed is never used
    finals = [json.load(open(f)) for f in tmp_path.glob("*/final.json")]
    assert len(finals) == 12 and {r["seed"] for r in finals} == {0, 1, 2}
    rows = list(csv.DictReader(open(tmp_path / "summary.csv")))
    assert len(rows) == 12 and all(r["status"] in ("passed", "failed") for r in rows)
    # a second call skips every finished run
    run_all.main(["--out-dir", str(tmp_path)], overrides=TINY)
    assert capsys.readouterr().out.count("skip") == 12


def test_divergence_is_recorded_and_script_continues(tmp_path, monkeypatch, capsys):
    real = run_all.run

    def fake(cfg):
        if cfg["mechanism"] == "rope" and cfg["seed"] == 1:
            raise FloatingPointError("non-finite loss at step 7")
        return real(cfg)

    monkeypatch.setattr(run_all, "run", fake)
    rows = run_all.main(["--out-dir", str(tmp_path)], overrides=TINY)
    assert len(list(tmp_path.glob("*/final.json"))) == 12          # nothing was skipped
    bad = json.load(open(tmp_path / "rope_seed1" / "final.json"))
    assert bad["diverged"] is True and bad["passed_failure_rule"] is False
    status = {(r["mechanism"], r["seed"]): r["status"] for r in rows}
    assert status[("rope", 1)] == "DIVERGED"
    assert sum(s == "DIVERGED" for s in status.values()) == 1
    assert "DIVERGED" in capsys.readouterr().out


def test_other_errors_stop_the_script(tmp_path, monkeypatch):
    def fake(cfg):
        raise RuntimeError("a real bug")

    monkeypatch.setattr(run_all, "run", fake)
    with pytest.raises(RuntimeError):
        run_all.main(["--out-dir", str(tmp_path)], overrides=TINY)
    assert not list(tmp_path.glob("*/final.json"))                  # no run was marked finished
