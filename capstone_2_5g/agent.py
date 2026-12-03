"""Capstone 2 (5G NR): ReAct loop that finds cell congestion and signal drops."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_kpis|query_sla|write_report|check_link_budget|rank_pareto_cells|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_kpis(filepath), query_sla(query_text), write_report(filepath, content), "
                    "check_link_budget(tx_power_dbm, path_loss_db, rx_sens_dbm, margin_target_db), rank_pareto_cells(filepath, top_n), FINAL_ANSWER(). "
                    "Use relative workspace paths (e.g. 'data', 'out/nr_report.md') and keep report under 150 words."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": goal,
                        "precedents": precedents[-3:],
                        "trace": [
                            {
                                **row,
                                "observation": (
                                    obs_str[:1200] + f"... [truncated {len(obs_str) - 1200} chars]"
                                    if len(obs_str := json.dumps(row.get("observation"))) > 1200
                                    else row.get("observation")
                                ),
                            }
                            for row in history[-5:]
                        ]
                        if (history := trace)
                        else [],
                    }
                ),
            },
        ],
        "temperature": 0.1,
        "max_tokens": 550,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = None
    for attempt in range(4):
        req_body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 700
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=req_body,
            timeout=30,
        )
        if resp.status_code in (400, 429) and attempt < 3:
            if resp.status_code == 429:
                retry_after = resp.headers.get("Retry-After")
                try:
                    wait_s = min(float(retry_after) if retry_after else float(4 * (2**attempt)), 25.0)
                except ValueError:
                    wait_s = min(float(4 * (2**attempt)), 25.0)
            else:
                wait_s = min(1.0 * (attempt + 1), 5.0)
            time.sleep(wait_s)
            continue
        resp.raise_for_status()
        raw = resp.json()["choices"][0]["message"]["content"].strip()
        start, end = raw.find("{"), raw.rfind("}")
        try:
            return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)
        except json.JSONDecodeError:
            if attempt == 3:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError("Groq decision retries exhausted.")


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], kpi_rel: str) -> dict:
    warm = any("gnb_kpis" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read 5G KPI JSON directly.", "tool": "read_kpis", "args": {"filepath": kpi_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Open default root KPI export.", "tool": "read_kpis", "args": {"filepath": "missing_gnb.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by inspecting data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = kpi_rel if (kpi_rel != "data/gnb_kpis.json") else f"data/{entries[0]}" if entries else kpi_rel
            return {"thought": f"Inspect discovered KPI file {target}.", "tool": "read_kpis", "args": {"filepath": target}}

    kpi_obs = next((r["observation"] for r in reversed(trace) if r["tool"] == "read_kpis" and r["observation"].get("ok")), {})
    records = kpi_obs.get("records", [])
    quarantined = kpi_obs.get("quarantined", [])
    if step <= (2 if warm else 4) and not any(r["tool"] == "query_sla" for r in trace):
        return {"thought": "Lookup 5G NR PRB congestion and SINR thresholds.", "tool": "query_sla", "args": {"query_text": "PRB utilization and SINR threshold"}}

    degraded = [r["cell_id"] for r in records if r.get("prb_pct", 0) > 85 or r.get("sinr_db", 20) < 3.0 or r.get("bler_pct", 0) > 10]
    degraded_preview = ", ".join(degraded[:10]) + (f" (+{len(degraded) - 10} more)" if len(degraded) > 10 else "")
    report = (
        "# 5G NR gNodeB Triage Report\n\n"
        f"- **Valid Cells Analyzed**: {len(records)}\n"
        f"- **Quarantined Corrupt Rows**: {len(quarantined)}\n"
        f"- **Degraded Cells ({len(degraded)})**: {degraded_preview if degraded else 'None'}\n"
    )
    return {"thought": "Write 5G NR triage Markdown report.", "tool": "write_report", "args": {"filepath": "out/nr_report.md", "content": report}}


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    kpi_rel: str = "data/gnb_kpis.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, kpi_rel) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision["tool"]
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = f"Inspect '{kpi_rel}' in data/ directly before verifying PRB/SINR SLA limits."
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Triage 5G NR cell PRB congestion and interference.")
    ap.add_argument("--kpis", default="data/gnb_kpis.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, kpi_rel=args.kpis, mock_llm=args.mock_llm), indent=2))
