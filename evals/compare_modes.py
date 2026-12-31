"""Head-to-head evaluation comparing vector_only vs hybrid modes across 44 golden cases."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from agent.query_graph import build_query_graph, run_compliance_query
from evals.triage import triage_failed_case
from knowledge.graph_store import GraphStore
from knowledge.rag_benchmark import METRICS_PATH, REPORT_PATH
from knowledge.rag_store import RAGStore

DATASET_PATH = Path(__file__).resolve().parent / "golden_dataset.json"


def evaluate_case_outcome(case: dict[str, Any], brief: dict[str, Any]) -> tuple[bool, list[str]]:
    """Evaluate a ComplianceBrief against a single golden dataset expectation."""
    reasons: list[str] = []
    expect_abs = bool(case["expect_abstained"])
    actual_abs = bool(brief.get("abstained"))

    if expect_abs != actual_abs:
        reasons.append(f"abstained expected={expect_abs} got={actual_abs}")
        return False, reasons

    if expect_abs:
        return True, []

    expected_rfc = case.get("expected_rfc")
    expected_sec = case.get("expected_section_prefix")
    citations = list(brief.get("citations", []))
    if expected_rfc is not None:
        matched_cit = any(
            int(c["rfc_number"]) == int(expected_rfc)
            and (
                not expected_sec
                or str(c["section"]) == str(expected_sec)
                or str(c["section"]).startswith(f"{expected_sec}.")
            )
            for c in citations
        )
        if not matched_cit:
            reasons.append(
                f"missing citation RFC {expected_rfc} §{expected_sec} in "
                f"{[(c['rfc_number'], c['section']) for c in citations]}"
            )

    expected_sup = bool(case.get("expect_superseded"))
    actual_sup = bool(brief.get("superseded_clauses"))
    if expected_sup and not actual_sup:
        reasons.append("expected superseded_clauses drift tag, got []")

    expected_bcp = case.get("expected_bcp14_level")
    if expected_bcp and brief.get("bcp14_level") != expected_bcp:
        reasons.append(f"bcp14 expected={expected_bcp} got={brief.get('bcp14_level')}")

    return len(reasons) == 0, reasons


async def run_mode_comparison() -> dict[str, Any]:
    """Execute all golden cases in vector_only vs hybrid and record metrics + triage."""
    dataset: list[dict[str, Any]] = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    graph_store = GraphStore()
    rag_store = RAGStore()
    app = build_query_graph(graph_store, rag_store)

    llm_label = os.environ.get("LLM_MODE", "mock")
    summary: dict[str, Any] = {"llm_mode": llm_label, "total_cases": len(dataset), "modes": {}}

    for mode in ("vector_only", "hybrid"):
        passed = 0
        by_cat: dict[str, dict[str, int]] = {}
        failures: list[dict[str, Any]] = []

        for case in dataset:
            cat = str(case["category"])
            by_cat.setdefault(cat, {"passed": 0, "total": 0})
            by_cat[cat]["total"] += 1

            state = await run_compliance_query(app, case["query"], mode=mode)
            brief = state["final_brief"]
            ok, reasons = evaluate_case_outcome(case, brief)
            if ok:
                passed += 1
                by_cat[cat]["passed"] += 1
            else:
                tri = triage_failed_case(
                    case,
                    brief,
                    state.get("node_traces", []),
                    tool_errors=state.get("tool_errors", []),
                    retrieved_chunks=state.get("retrieved_chunks", []),
                    reconciled_chunks=state.get("reconciled_chunks", []),
                )
                failures.append({"id": case["id"], "category": cat, "reasons": reasons, "triage": tri})

        cat_acc = {
            k: round(v["passed"] / v["total"], 4) if v["total"] else 0.0 for k, v in by_cat.items()
        }
        summary["modes"][mode] = {
            "passed": passed,
            "total": len(dataset),
            "overall_accuracy": round(passed / len(dataset), 4),
            "by_category": by_cat,
            "category_accuracy": cat_acc,
            "failure_count": len(failures),
            "sample_failures": failures[:5],
        }

    v_drift = summary["modes"]["vector_only"]["category_accuracy"].get("spec_drift", 0.0)
    h_drift = summary["modes"]["hybrid"]["category_accuracy"].get("spec_drift", 0.0)
    v_all = summary["modes"]["vector_only"]["overall_accuracy"]
    h_all = summary["modes"]["hybrid"]["overall_accuracy"]
    summary["spec_drift_delta"] = round(h_drift - v_drift, 4)
    summary["overall_delta"] = round(h_all - v_all, 4)

    # Persist into benchmark_metrics.json
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    metrics["mode_comparison"] = summary
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    _append_comparison_to_report(summary)
    return summary


def _append_comparison_to_report(summary: dict[str, Any]) -> None:
    if not REPORT_PATH.exists():
        existing = "# RAG Retrieval & Spec-Drift Benchmark Report\n"
    else:
        existing = REPORT_PATH.read_text(encoding="utf-8")

    marker = "## 2. Head-to-Head Mode Comparison"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"

    vo = summary["modes"]["vector_only"]
    hy = summary["modes"]["hybrid"]
    lines = [
        "",
        f"{marker} (`LLM_MODE={summary['llm_mode']}`, {summary['total_cases']} Golden Cases)",
        "",
        "| Category | Vector-Only Accuracy | Hybrid Ontology Accuracy | Delta |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for cat in ("active_bcp14", "spec_drift", "unanswerable", "adversarial"):
        va = vo["category_accuracy"].get(cat, 0.0)
        ha = hy["category_accuracy"].get(cat, 0.0)
        lines.append(f"| `{cat}` | {va * 100:.1f}% | {ha * 100:.1f}% | {(ha - va) * 100:+.1f}% |")
    lines.append(
        f"| **Overall** | **{vo['overall_accuracy'] * 100:.1f}%** | "
        f"**{hy['overall_accuracy'] * 100:.1f}%** | **{summary['overall_delta'] * 100:+.1f}%** |"
    )
    lines.extend(
        [
            "",
            f"**Spec-Drift Accuracy Lift (Hybrid vs. Pure RAG):** `{summary['spec_drift_delta'] * 100:+.1f} pp`",
            "",
        ]
    )
    REPORT_PATH.write_text(existing + "\n".join(lines), encoding="utf-8")


def main() -> None:
    summary = asyncio.run(run_mode_comparison())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
