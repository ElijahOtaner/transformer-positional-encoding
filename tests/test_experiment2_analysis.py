import json

import pytest

from scripts.experiment2_analysis import (primary_test, kaplan_meier, rmst, tag_rebuild_step, read_tag_series,
                                 checksum_mismatches, load, report)
from scripts.experiment2_runner import ARMS, SEEDS, run_dir


@pytest.mark.parametrize("e12,e1,p", [(6, 1, 0.041), (7, 1, 0.010), (6, 2, 0.132), (4, 0, 0.077)])
def test_fisher_matches_preregistered_reference_values(e12, e1, p):
    assert primary_test(e12, e1)[0] == pytest.approx(p, abs=0.002)  # prereg values are rounded


def test_verdicts():
    assert primary_test(6, 1)[1] == "supported"
    assert primary_test(6, 2)[1] == "inconclusive"
    assert primary_test(8, 4)[1] == "refuted"
    assert primary_test(5, 1)[1] == "inconclusive"        # p = 0.12
    assert primary_test(8, 3)[1] == "supported"           # p = 0.026


def test_kaplan_meier_and_rmst_by_hand():
    times = [1000, 3000, None, None]                       # 2 escapes, 2 censored at 30,000
    assert kaplan_meier(times) == [(0, 1.0), (1000, 0.75), (3000, 0.5)]
    # area = 1.0*1000 + 0.75*2000 + 0.5*27000
    assert rmst(times) == pytest.approx(1000 + 1500 + 13500)
    assert rmst([None] * 8) == 30_000                       # nobody escapes: the full window
    assert kaplan_meier([500, 500]) == [(0, 1.0), (500, 0.0)]   # ties


def test_tag_rebuild_step():
    tau = {1000: 0.46, 2000: 0.11, 3000: 0.17, 4000: 0.85, 5000: 0.95}
    assert tag_rebuild_step(tau, s_esc=4500) == 4000        # argmin at 2000, first >= 0.80 after it
    assert tag_rebuild_step({1000: 0.9, 2000: 0.1, 3000: 0.3}, 2500) is None
    # a high tau before the minimum does not count
    assert tag_rebuild_step({1000: 0.9, 2000: 0.1, 3000: 0.81}, 3000) == 3000


def test_read_tag_series(tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("step    input   block1\n250     0.014   0.020\n500     0.016   0.912\n")
    assert read_tag_series(p) == {250: 0.020, 500: 0.912}


def _fake_root(tmp_path, esc_arm_seeds=(), bad_checksum=None):
    for a in ARMS:
        for s in SEEDS:
            d = run_dir(tmp_path, a, s)
            d.mkdir(parents=True)
            v = 0.95 if (a, s) in esc_arm_seeds else 0.3
            chk = 999 if (a, s) == bad_checksum else s
            lines = ["step,data_checksum,A8,A16,A32"] + [f"{st},{chk},1.0,{v},{v}" for st in (29_750, 30_000)]
            (d / "log.csv").write_text("\n".join(lines) + "\n")
            (d / "final.json").write_text(json.dumps({"steps": 30_000, "device": "cuda", "gpu": "Tesla T4",
                                                      "passed_failure_rule": v > 0.9, "min_short_A": v}))
    return tmp_path


def test_checksum_mismatch_is_detected(tmp_path):
    runs = load(_fake_root(tmp_path, bad_checksum=("alibi_b2", 303)))
    assert checksum_mismatches(runs) == [(303, 29_750), (303, 30_000)]


def test_report_counts_end_to_end(tmp_path):
    esc = {("alibi", s) for s in SEEDS[:7]} | {("alibi_b1", 300)}
    text = report(load(_fake_root(tmp_path, esc)))
    assert "B12 7/8 vs B1 1/8" in text and "SUPPORTED" in text
    assert "data checksum mismatches across arms: 0" in text
