#!/usr/bin/env python3
"""Aggregate the MLflow traces: latency, success rate, tokens, spend.

The MLflow UI is good at one trace and weak at totals, which is the half of
observability this covers. Everything here reads traces the app already writes —
nothing is logged twice.

Usage (run as a module from backend/):
    python -m scripts.obs                       # last 7 days, live queries
    python -m scripts.obs --days 30 --experiment legal-rag-eval
    python -m scripts.obs --trace <trace_id>    # one query: answer + chunks retrieved

Or browse the same data in the UI (from the repo root):
    mlflow ui --backend-store-uri sqlite:///data/eval/mlflow.db
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_BACKEND_DIR))

import mlflow  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.services.tracing import init_tracing  # noqa: E402


def _pct(part: int, whole: int) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "n/a"


def _quantile(sorted_vals: list[float], q: float) -> float:
    """Nearest-rank percentile — no numpy, and exact enough for a latency readout."""
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def _question(trace) -> str:
    """The asked question out of the root span's serialized inputs."""
    try:
        return json.loads(trace.info.request_preview or "{}").get("question", "")
    except json.JSONDecodeError:  # preview is truncated on very long questions
        return (trace.info.request_preview or "")[:70]


def _cost(trace) -> float:
    raw = trace.info.trace_metadata.get("mlflow.trace.cost")
    if not raw:
        return 0.0
    return json.loads(raw).get("total_cost", 0.0) if isinstance(raw, str) else raw.get("total_cost", 0.0)


def summarize(traces: list, days: int) -> None:
    if not traces:
        print(f"  no traces in the last {days} day(s) — ask a question first")
        return

    n = len(traces)
    # A trace is a success only if it neither errored nor came back empty-handed;
    # `outcome` is set by rag._outcome, ERROR state is set by MLflow on an exception.
    outcomes: dict[str, int] = {}
    for t in traces:
        key = "error" if t.info.state == "ERROR" else t.info.tags.get("outcome", "unknown")
        outcomes[key] = outcomes.get(key, 0) + 1
    ok = outcomes.get("ok", 0)

    latencies = sorted(float(t.info.execution_duration or 0) for t in traces)
    tok_in = sum((t.info.token_usage or {}).get("input_tokens", 0) for t in traces)
    tok_out = sum((t.info.token_usage or {}).get("output_tokens", 0) for t in traces)
    spend = sum(_cost(t) for t in traces)

    modes: dict[str, int] = {}
    for t in traces:
        m = t.info.tags.get("mode", "?")
        modes[m] = modes.get(m, 0) + 1

    detail = "  ".join(f"{k} {v}" for k, v in sorted(outcomes.items()) if k != "ok")
    print(f"\n=== last {days} day(s) ===")
    print(f"  traces      {n:<8} success {_pct(ok, n)}   {detail}")
    print(f"  latency     p50 {_quantile(latencies, 0.5)/1000:.1f}s   "
          f"p95 {_quantile(latencies, 0.95)/1000:.1f}s   max {latencies[-1]/1000:.1f}s")
    print(f"  tokens      {tok_in:,} in / {tok_out:,} out")
    print(f"  cost        ${spend:.4f} total   ${spend/n:.5f} / trace")
    print(f"  by mode     {'   '.join(f'{k} {v}' for k, v in sorted(modes.items()))}")

    slowest = sorted(traces, key=lambda t: t.info.execution_duration or 0, reverse=True)[:5]
    print("\n  slowest:")
    for t in slowest:
        print(f"    {(t.info.execution_duration or 0)/1000:6.1f}s  ${_cost(t):.5f}  "
              f"{t.info.trace_id}  {_question(t)[:70]}")
    print(f"\n  inspect one:  python -m scripts.obs --trace {slowest[0].info.trace_id}")


def show_trace(trace_id: str) -> None:
    """Print one query end to end: what was asked, what came back, what it read."""
    trace = mlflow.get_trace(trace_id)
    if not trace:
        print(f"  no trace {trace_id}")
        return
    info = trace.info
    print(f"\n=== {trace_id} ===")
    print(f"  {info.state}  {(info.execution_duration or 0)/1000:.1f}s  "
          f"${_cost(trace):.5f}  tokens={info.token_usage}")
    print(f"  tags: {', '.join(f'{k}={v}' for k, v in info.tags.items() if not k.startswith('mlflow.'))}")

    for span in trace.data.spans:
        if span.span_type == "RETRIEVER":
            docs = span.outputs or []
            print(f"\n  retrieved {len(docs)} chunk(s):")
            for d in docs[:10]:
                meta = d.get("metadata", {})
                preview = " ".join((d.get("page_content") or "").split())[:90]
                print(f"    p.{meta.get('pages'):<8} {str(meta.get('act_name'))[:18]:18} "
                      f"§{str(meta.get('section_number')):<6} rrf={meta.get('rrf_score')}  {preview}…")

    root = trace.data.spans[0] if trace.data.spans else None
    answer = (root.outputs or {}).get("answer_markdown") if root else None
    if answer:
        print(f"\n  answer:\n{answer}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7)
    ap.add_argument("--experiment", default=None, help="default: the app's experiment")
    ap.add_argument("--trace", default=None, help="print one trace in full")
    ap.add_argument("--max", type=int, default=5000, help="cap on traces fetched")
    args = ap.parse_args()

    settings = get_settings()
    init_tracing(settings, experiment=args.experiment)

    if args.trace:
        show_trace(args.trace)
        return

    since = int((datetime.now(timezone.utc) - timedelta(days=args.days)).timestamp() * 1000)
    traces = mlflow.search_traces(
        filter_string=f"timestamp_ms > {since}",
        max_results=args.max,
        return_type="list",
    )
    summarize(traces, args.days)


if __name__ == "__main__":
    main()
