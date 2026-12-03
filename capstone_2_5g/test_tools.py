"""Capstone 2 (5G NR): Test KPI quarantine, path recovery, and memory recall."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from capstone_2_5g.agent import run_agent
from capstone_2_5g.tools import read_kpis


def test_5g_quarantines_corrupt_and_recovers(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal = "Triage 5G NR cell PRB congestion and interference."
    r1 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert (tmp_path / "out" / "nr_report.md").exists()

    r2 = run_agent(goal, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]

    (tmp_path / "data" / "nan_kpis.json").write_text('[{"cell_id": "C1", "prb_pct": "bad", "sinr_db": 10, "bler_pct": 1}]', encoding="utf-8")
    res = read_kpis(tmp_path, "data/nan_kpis.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1


def test_check_link_budget_and_rank_pareto_cells(tmp_path: Path):
    from capstone_2_5g.tools import TOOL_REGISTRY, check_link_budget, rank_pareto_cells

    assert "check_link_budget" in TOOL_REGISTRY
    assert "rank_pareto_cells" in TOOL_REGISTRY

    ok_res = check_link_budget(tmp_path, tx_power_dbm=43.0, path_loss_db=120.0, rx_sens_dbm=-90.0, margin_target_db=10.0)
    assert ok_res["ok"] is True
    assert ok_res["margin_db"] == 13.0
    assert ok_res["meets_target"] is True

    fail_margin = check_link_budget(tmp_path, tx_power_dbm=30.0, path_loss_db=120.0, rx_sens_dbm=-95.0, margin_target_db=10.0)
    assert fail_margin["ok"] is True
    assert fail_margin["meets_target"] is False

    for bad_kwargs in (
        {"tx_power_dbm": None, "path_loss_db": 100, "rx_sens_dbm": -90, "margin_target_db": 5},
        {"tx_power_dbm": "43", "path_loss_db": 100, "rx_sens_dbm": -90, "margin_target_db": 5},
        {"tx_power_dbm": float("nan"), "path_loss_db": 100, "rx_sens_dbm": -90, "margin_target_db": 5},
    ):
        bad = check_link_budget(tmp_path, **bad_kwargs)
        assert bad["ok"] is False and "error" in bad

    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "kpis.json").write_text(
        json.dumps(
            [
                {"cell_id": "C-OK", "prb_pct": 50.0, "sinr_db": 15.0, "bler_pct": 1.0},
                {"cell_id": "C-MID", "prb_pct": 90.0, "sinr_db": 5.0, "bler_pct": 2.0},
                {"cell_id": "C-BAD", "prb_pct": 95.0, "sinr_db": 0.0, "bler_pct": 20.0},
            ]
        ),
        encoding="utf-8",
    )
    ranked = rank_pareto_cells(tmp_path, "data/kpis.json", top_n=5)
    assert ranked["ok"] is True
    assert ranked["total_breaching"] == 2
    assert ranked["ranked_cells"][0]["cell_id"] == "C-BAD"

    missing = rank_pareto_cells(tmp_path, "data/missing.json")
    assert missing["ok"] is False and "error" in missing

    (tmp_path / "data" / "corrupt.json").write_text("{bad json", encoding="utf-8")
    corrupt = rank_pareto_cells(tmp_path, "data/corrupt.json")
    assert corrupt["ok"] is False and "error" in corrupt


def test_all_five_fault_classes_and_registry(tmp_path: Path, monkeypatch):
    from unittest.mock import MagicMock
    from capstone_2_5g import agent as nr_agent
    from capstone_2_5g.tools import TOOL_REGISTRY, list_dir, read_kpis, write_report

    assert set(TOOL_REGISTRY.keys()) == {
        "list_dir",
        "read_kpis",
        "query_sla",
        "write_report",
        "check_link_budget",
        "rank_pareto_cells",
    }

    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "real.json").write_text("[]", encoding="utf-8")

    # 1. Missing file returns ok=False with path hints
    missing = read_kpis(tmp_path, "data/missing.json")
    assert missing["ok"] is False
    assert missing["error"] == "FileNotFoundError"
    assert "data/real.json" in missing.get("hints", [])

    # 2. Quarantine NaN string, null, non-numeric, missing cell_id, and out-of-range
    (tmp_path / "data" / "faults.json").write_text(
        json.dumps(
            [
                {"cell_id": "OK-1", "prb_pct": 50.0, "sinr_db": 12.0, "bler_pct": 1.0},
                {"cell_id": "BAD-NAN", "prb_pct": "NaN", "sinr_db": 12.0, "bler_pct": 1.0},
                {"cell_id": "BAD-NULL", "prb_pct": 50.0, "sinr_db": None, "bler_pct": 1.0},
                {"cell_id": "BAD-STR", "prb_pct": 50.0, "sinr_db": 12.0, "bler_pct": "oops"},
                {"prb_pct": 50.0, "sinr_db": 12.0, "bler_pct": 1.0},
                {"cell_id": "BAD-RANGE", "prb_pct": 145.0, "sinr_db": 12.0, "bler_pct": 1.0},
            ]
        ),
        encoding="utf-8",
    )
    q_res = read_kpis(tmp_path, "data/faults.json")
    assert q_res["ok"] is True
    assert [r["cell_id"] for r in q_res["records"]] == ["OK-1"]
    assert len(q_res["quarantined"]) == 5

    # Also verify real capstone_2_5g/data/gnb_kpis.json validates all 1003 rows and returns full summary counts
    repo_res = read_kpis(Path(__file__).resolve().parent, "data/gnb_kpis.json")
    assert repo_res["ok"] is True
    assert repo_res["total_rows"] == 1003
    assert repo_res["valid_count"] == 1000
    assert repo_res["quarantined_count"] == 3
    assert repo_res["breaching_count"] + repo_res["ok_count"] == repo_res["valid_count"]
    assert repo_res["quarantine_reasons"] == {"NaN_or_non_numeric": 2, "out_of_range": 1}
    assert len(repo_res["records"]) == 1000
    assert len(repo_res["quarantined"]) == 3

    # Verify single-argument and keyword-only call styles work without TypeError
    single_arg_res = read_kpis("data/gnb_kpis.json")
    assert single_arg_res["ok"] is True and single_arg_res["total_rows"] == 1003
    kw_res = read_kpis(filepath="data/gnb_kpis.json")
    assert kw_res["ok"] is True and kw_res["total_rows"] == 1003

    # 3. Corrupt JSON caught cleanly via JSONDecodeError
    (tmp_path / "data" / "corrupt.json").write_text("[{broken", encoding="utf-8")
    bad_json = read_kpis(tmp_path, "data/corrupt.json")
    assert bad_json["ok"] is False
    assert bad_json["error"] == "JSONDecodeError"

    # 4. Path traversal blocked on list_dir, read_kpis, and write_report
    for fn_call in (
        lambda: list_dir(tmp_path, "../../"),
        lambda: read_kpis(tmp_path, "../../.env"),
        lambda: write_report(tmp_path, "../../escape.txt", "nope"),
    ):
        trav = fn_call()
        assert trav["ok"] is False
        assert trav["error"] == "PermissionError"

    # 5. Retry Groq 400 and 429 errors in agent.py with backoff
    monkeypatch.setenv("GROQ_API_KEY", "test_key_for_retry")
    monkeypatch.setattr(nr_agent.time, "sleep", lambda _s: None)

    resp_429 = MagicMock(status_code=429, headers={"Retry-After": "0.1"})
    resp_400 = MagicMock(status_code=400, headers={})
    resp_200 = MagicMock(status_code=200, headers={})
    resp_200.json.return_value = {
        "choices": [{"message": {"content": '{"thought":"done","tool":"FINAL_ANSWER","args":{}}'}}]
    }
    calls = iter([resp_429, resp_400, resp_200])
    monkeypatch.setattr(nr_agent.requests, "post", lambda *a, **kw: next(calls))

    decision = nr_agent._llm_decide("goal", [], [])
    assert decision["tool"] == "FINAL_ANSWER"


def test_schema_error_inf_and_optional_workdir(tmp_path: Path):
    from capstone_2_5g.tools import check_link_budget, list_dir, rank_pareto_cells, read_kpis

    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    # Wrong root JSON type -> SchemaError
    (tmp_path / "data" / "object_root.json").write_text('{"cell_id": "C1"}', encoding="utf-8")
    schema_err = read_kpis(tmp_path, "data/object_root.json")
    assert schema_err["ok"] is False
    assert schema_err["error"] == "SchemaError"

    # Infinite value in check_link_budget -> ValidationError
    inf_budget = check_link_budget(
        tx_power_dbm=float("inf"),
        path_loss_db=100.0,
        rx_sens_dbm=-90.0,
        margin_target_db=10.0,
    )
    assert inf_budget["ok"] is False
    assert inf_budget["error"] == "ValidationError"

    # Optional workdir support for list_dir and rank_pareto_cells
    dir_res = list_dir("data")
    assert dir_res["ok"] is True and "gnb_kpis.json" in dir_res["entries"]

    ranked = rank_pareto_cells("data/gnb_kpis.json", top_n=5)
    assert ranked["ok"] is True and len(ranked["ranked_cells"]) == 5
