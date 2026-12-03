"""Capstone 2 (5G NR): Six sandboxed radio KPI and RF engineering tools."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb


def _default_workdir() -> Path:
    return Path(__file__).resolve().parent


def _resolve_sandbox_path(workdir: Path, rel_path: str) -> tuple[Path | None, dict | None]:
    if not isinstance(rel_path, str) or not rel_path.strip():
        return None, {"ok": False, "error": "ValidationError", "detail": "Path must be a non-empty string."}
    base = workdir.resolve()
    target = (base / rel_path).resolve()
    if not target.is_relative_to(base):
        return None, {"ok": False, "error": "PermissionError", "detail": f"Path '{rel_path}' escapes workspace."}
    return target, None


def _data_hints(workdir: Path) -> list[str]:
    data_dir = workdir / "data"
    return sorted(f"data/{p.name}" for p in data_dir.iterdir() if p.is_file()) if data_dir.is_dir() else []


def list_dir(workdir: Path | str | None = None, directory: str = ".") -> dict:
    try:
        if isinstance(workdir, str) and directory == ".":
            directory = workdir
            base_dir = _default_workdir()
        else:
            base_dir = _default_workdir() if workdir is None else Path(workdir)
        target, err = _resolve_sandbox_path(base_dir, directory)
        if err is not None or target is None:
            return err or {"ok": False, "error": "PermissionError", "detail": "Invalid path."}
        if not target.is_dir():
            return {
                "ok": False,
                "error": "FileNotFoundError",
                "detail": f"Missing directory '{directory}'.",
                "hints": _data_hints(base_dir),
            }
        return {"ok": True, "entries": sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _is_valid_kpi_number(val: object) -> bool:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def read_kpis(workdir: Path | str | None = None, filepath: str | None = None) -> dict:
    try:
        if filepath is None:
            if isinstance(workdir, str):
                filepath = workdir
                workdir = Path(__file__).resolve().parent
            else:
                return {"ok": False, "error": "ValidationError", "detail": "Missing required 'filepath' argument."}
        base_dir = Path(__file__).resolve().parent if workdir is None else Path(workdir)
        target, err = _resolve_sandbox_path(base_dir, filepath)
        if err is not None or target is None:
            return err or {"ok": False, "error": "PermissionError", "detail": "Invalid path."}
        if not target.is_file():
            return {
                "ok": False,
                "error": "FileNotFoundError",
                "detail": f"Missing '{filepath}'.",
                "hints": _data_hints(base_dir),
            }
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return {
                "ok": False,
                "error": "JSONDecodeError",
                "detail": f"Corrupt JSON in '{filepath}': {exc.msg} (line {exc.lineno}, col {exc.colno}).",
                "filepath": filepath,
            }
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON array of cell KPIs."}

        valid, quarantined = [], []
        breaching_count = 0
        quarantine_reasons: dict[str, int] = {}
        for idx, row in enumerate(raw):
            if not isinstance(row, dict):
                quarantined.append({"index": idx, "reason": "malformed_row"})
                quarantine_reasons["malformed_row"] = quarantine_reasons.get("malformed_row", 0) + 1
                continue
            cell_id = row.get("cell_id")
            if not isinstance(cell_id, str) or not cell_id.strip():
                quarantined.append({"index": idx, "cell_id": cell_id, "reason": "missing_cell_id"})
                quarantine_reasons["missing_cell_id"] = quarantine_reasons.get("missing_cell_id", 0) + 1
                continue

            prb_raw = row.get("prb_pct")
            sinr_raw = row.get("sinr_db")
            bler_raw = row.get("bler_pct")
            if not all(_is_valid_kpi_number(v) for v in (prb_raw, sinr_raw, bler_raw)):
                quarantined.append({"index": idx, "cell_id": cell_id, "reason": "NaN_or_non_numeric"})
                quarantine_reasons["NaN_or_non_numeric"] = quarantine_reasons.get("NaN_or_non_numeric", 0) + 1
                continue

            prb = float(prb_raw)
            sinr = float(sinr_raw)
            bler = float(bler_raw)
            if not (0.0 <= prb <= 100.0) or not (-30.0 <= sinr <= 100.0) or not (0.0 <= bler <= 100.0):
                quarantined.append({"index": idx, "cell_id": cell_id, "reason": "out_of_range"})
                quarantine_reasons["out_of_range"] = quarantine_reasons.get("out_of_range", 0) + 1
                continue

            if prb > 85.0 or sinr < 3.0 or bler > 10.0:
                breaching_count += 1
            valid.append(row)
        return {
            "ok": True,
            "filepath": filepath,
            "total_rows": len(raw),
            "valid_count": len(valid),
            "quarantined_count": len(quarantined),
            "breaching_count": breaching_count,
            "ok_count": len(valid) - breaching_count,
            "quarantine_reasons": quarantine_reasons,
            "records": valid,
            "quarantined": quarantined,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def query_sla(workdir: Path, query_text: str) -> dict:
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": False, "error": "ValidationError", "detail": "'query_text' must be a non-empty string."}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("nr_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(2, col.count()), include=["documents", "distances"])
        return {"ok": True, "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])]}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    try:
        target, err = _resolve_sandbox_path(workdir, filepath)
        if err is not None or target is None:
            return err or {"ok": False, "error": "PermissionError", "detail": "Invalid path."}
        if not isinstance(content, str):
            return {"ok": False, "error": "ValidationError", "detail": "'content' must be a string."}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def _parse_finite_number(value: object, field_name: str) -> tuple[float | None, str | None]:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, f"Invalid or missing numeric field '{field_name}'."
    num = float(value)
    if not math.isfinite(num):
        return None, f"Non-finite value for '{field_name}'."
    return num, None


def check_link_budget(
    workdir: Path | None = None,
    tx_power_dbm: object = None,
    path_loss_db: object = None,
    rx_sens_dbm: object = None,
    margin_target_db: object = None,
) -> dict:
    try:
        _ = _default_workdir() if workdir is None else workdir
        parsed: dict[str, float] = {}
        for name, raw in (
            ("tx_power_dbm", tx_power_dbm),
            ("path_loss_db", path_loss_db),
            ("rx_sens_dbm", rx_sens_dbm),
            ("margin_target_db", margin_target_db),
        ):
            num, err = _parse_finite_number(raw, name)
            if err is not None or num is None:
                return {"ok": False, "error": "ValidationError", "detail": err}
            parsed[name] = num

        rx_power_dbm = round(parsed["tx_power_dbm"] - parsed["path_loss_db"], 2)
        margin_db = round(rx_power_dbm - parsed["rx_sens_dbm"], 2)
        target_db = round(parsed["margin_target_db"], 2)
        return {
            "ok": True,
            "rx_power_dbm": rx_power_dbm,
            "margin_db": margin_db,
            "margin_target_db": target_db,
            "meets_target": margin_db >= target_db,
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def rank_pareto_cells(
    workdir: Path | str | None = None,
    filepath: object = "data/gnb_kpis.json",
    top_n: object = 10,
) -> dict:
    try:
        if isinstance(workdir, str) and filepath == "data/gnb_kpis.json":
            filepath = workdir
            base_dir = _default_workdir()
        else:
            base_dir = _default_workdir() if workdir is None else Path(workdir)
        if not isinstance(filepath, str) or not filepath.strip():
            return {"ok": False, "error": "ValidationError", "detail": "Invalid 'filepath'."}
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            return {"ok": False, "error": "ValidationError", "detail": "'top_n' must be a positive integer."}

        kpi_res = read_kpis(base_dir, filepath)
        if not kpi_res.get("ok"):
            return kpi_res

        breaching: list[dict] = []
        for row in kpi_res["records"]:
            prb = float(row["prb_pct"])
            sinr = float(row["sinr_db"])
            bler = float(row["bler_pct"])

            breaches: list[str] = []
            score = 0.0
            if prb > 85.0:
                breaches.append("prb_congestion")
                score += prb - 85.0
            if sinr < 3.0:
                breaches.append("low_sinr")
                score += (3.0 - sinr) * 3.0
            if bler > 10.0:
                breaches.append("high_bler")
                score += (bler - 10.0) * 2.0

            if breaches:
                breaching.append(
                    {
                        "cell_id": row["cell_id"],
                        "prb_pct": prb,
                        "sinr_db": sinr,
                        "bler_pct": bler,
                        "breaches": breaches,
                        "severity_score": round(score, 2),
                    }
                )

        breaching.sort(key=lambda item: (-item["severity_score"], str(item["cell_id"])))
        return {
            "ok": True,
            "filepath": filepath,
            "total_breaching": len(breaching),
            "ranked_cells": breaching[:top_n],
            "quarantined": kpi_res.get("quarantined", []),
        }
    except Exception as exc:
        return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_kpis": read_kpis,
    "query_sla": query_sla,
    "write_report": write_report,
    "check_link_budget": check_link_budget,
    "rank_pareto_cells": rank_pareto_cells,
}
