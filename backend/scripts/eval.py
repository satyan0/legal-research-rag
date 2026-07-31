#!/usr/bin/env python3
"""Run the retrieval/RAG pipeline over data/eval/gold.jsonl and score it.

Reuses the real pipeline (`retrieve_chunks` / `run_query`) — no reimplementation.
Deterministic metrics only (Recall@k, MRR from `relevant_chunk_ids`; citation
validity + section-accuracy from the QueryResponse). RAGAS/faithfulness are left
for later — the per-row dump makes that a bolt-on.

Every run writes a timestamped folder AND appends one line to a history ledger,
so metric movement is trackable as you develop:

    data/eval/
      gold.jsonl
      history.jsonl                      <- one row per run (the trend)
      runs/<ts>[_label]/
        summary.json                     <- aggregate metrics + full config snapshot
        results.jsonl                    <- per-row raw (feeds RAGAS later)

Usage (run as a module from backend/):
    python -m scripts.eval                          # full gold set
    python -m scripts.eval --limit 30 --label baseline
    python -m scripts.eval --retrieval-only         # skip the LLM answer (cheaper)
    python -m scripts.eval --k 5 --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.entities import SpanType

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent
sys.path.insert(0, str(_BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.db import SessionLocal  # noqa: E402
from app.services.rag import retrieve_chunks, run_query  # noqa: E402
from app.services.tracing import init_tracing  # noqa: E402

_EVAL_DIR = _PROJECT_ROOT / "data" / "eval"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=_PROJECT_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _row_identity(row: dict) -> dict:
    """The gold fields carried onto every result row, so `_aggregate` can bucket it."""
    return {
        "id": row["id"],
        "act": row["act"],
        "question_type": row["question_type"],
        "names_section": row.get("question_names_section", False),
    }


async def _score_row(row: dict, settings, k: int, retrieval_only: bool, label: str) -> dict:
    """Run one gold question through the pipeline and score it.

    The `eval_row` span is the trace root, so the retrieval and answer spans nest under
    it and each row's tokens/cost are attributable to this run's label in the MLflow UI.
    """
    relevant = set(row["relevant_chunk_ids"])
    # Whole-corpus search (document_ids=None) — the Constitution stays in as a
    # distractor, which is the honest retrieval test.
    with mlflow.start_span("eval_row", span_type=SpanType.CHAIN) as span:
        span.set_inputs({"id": row["id"], "question": row["question"]})
        mlflow.update_current_trace(
            tags={"mode": "eval", "eval_label": label or "(none)",
                  "gold_id": row["id"], "act": row["act"]}
        )
        async with SessionLocal() as session:
            ranked_pairs = await retrieve_chunks(session, row["question"], settings, None)
            ranked = [str(c.id) for c, _score, _dist in ranked_pairs]

            hit_rank = next((i for i, cid in enumerate(ranked) if cid in relevant), None)
            out = {
                **_row_identity(row),
                "recall_at_k": 1.0 if hit_rank is not None and hit_rank < k else 0.0,
                "mrr": 1.0 / (hit_rank + 1) if hit_rank is not None else 0.0,
                "ranked_top": ranked[:k],
                "relevant": sorted(relevant),
            }

            if not retrieval_only:
                qr = await run_query(session, row["question"], settings, None)
                n_kept = len(qr.citations)          # citations with a valid reference
                n_ref_err = len(qr.citation_warnings)  # dropped: broken references
                cited_ids = [c.chunk_id for c in qr.citations]
                # (B) reference validity and quote-verified are separate signals
                emitted = n_kept + n_ref_err
                out["citation_validity"] = (n_kept / emitted) if emitted else None
                verifiable = [c.quote_verified for c in qr.citations if c.quote_verified is not None]
                out["quote_verified_rate"] = (
                    sum(verifiable) / len(verifiable) if verifiable else None
                )
                out["citation_section_accuracy"] = (
                    float(any(cid in relevant for cid in cited_ids)) if n_kept else None
                )
                out["answer_markdown"] = qr.answer_markdown
                out["citations"] = cited_ids
        span.set_outputs({m: out.get(m) for m in ("recall_at_k", "mrr", "citation_validity")})
    return out


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(statistics.mean(vals), 4) if vals else None


def _aggregate(results: list[dict]) -> dict:
    metrics = ["recall_at_k", "mrr", "citation_validity", "quote_verified_rate",
               "citation_section_accuracy"]
    agg = {"n": len(results), "overall": {m: _mean([r.get(m) for r in results]) for m in metrics}}
    for dim in ("act", "question_type", "names_section"):
        buckets: dict = collections.defaultdict(list)
        for r in results:
            buckets[r[dim]].append(r)
        agg[f"by_{dim}"] = {
            str(key): {"n": len(rs), **{m: _mean([r.get(m) for r in rs]) for m in metrics}}
            for key, rs in sorted(buckets.items(), key=lambda kv: str(kv[0]))
        }
    return agg


def _print_summary(agg: dict, hist_path: Path) -> None:
    o = agg["overall"]
    print(f"\n=== metrics (n={agg['n']}) ===")
    for m, v in o.items():
        if v is not None:
            print(f"  {m:26} {v}")
    print("\n  by act:")
    for act, s in agg["by_act"].items():
        print(f"    {act:12} recall@k={s['recall_at_k']}  mrr={s['mrr']}  (n={s['n']})")
    print("  by question_type:")
    for qt, s in agg["by_question_type"].items():
        print(f"    {qt:20} recall@k={s['recall_at_k']}  mrr={s['mrr']}  (n={s['n']})")
    # trend: last few runs from the ledger
    if hist_path.exists():
        print("\n  trend (recall@k / mrr, latest last):")
        for h in _read_jsonl(hist_path)[-6:]:
            print(f"    {h['ts'][:19]}  {h.get('label',''):12} "
                  f"recall@k={h['recall_at_k']}  mrr={h['mrr']}  ({h['n']} rows, {h['git']})")


def _log_mlflow(summary: dict) -> None:
    """Log this run's params+metrics to MLflow (tracking URI already set by init_tracing).

    Per-run artifacts still live in runs/<ts>/; MLflow holds the comparison UI, and the
    per-row traces logged during scoring. Browse (from repo root):
        mlflow ui --backend-store-uri sqlite:///data/eval/mlflow.db
    """
    agg = summary["metrics"]
    with mlflow.start_run(run_name=summary["label"] or summary["ts"]):
        mlflow.log_params({**summary["config"], "k": summary["k"], "n": agg["n"],
                           "git": summary["git"], "retrieval_only": summary["retrieval_only"]})
        # overall metrics + per-bucket recall for parallel-coords comparison
        flat = {m: v for m, v in agg["overall"].items() if v is not None}
        for dim in ("by_act", "by_question_type"):
            for name, s in agg[dim].items():
                if s.get("recall_at_k") is not None:
                    flat[f"recall/{name}"] = s["recall_at_k"]
        mlflow.log_metrics(flat)
    print(f"  logged run + {agg['n']} row trace(s) to mlflow")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=str(_EVAL_DIR / "gold.jsonl"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None, help="score only first N rows")
    ap.add_argument("--retrieval-only", action="store_true", help="skip the LLM answer")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--label", default="", help="short tag for this run")
    args = ap.parse_args()

    settings = get_settings()
    init_tracing(settings, experiment="legal-rag-eval")
    gold = _read_jsonl(Path(args.gold))
    if args.limit:
        gold = gold[: args.limit]
    print(f"scoring {len(gold)} rows  (k={args.k}, retrieval_only={args.retrieval_only}, "
          f"embed={settings.embedding_backend}, llm={settings.llm_backend}, "
          f"beam={settings.beam_queries}, agentic={settings.agentic_mode})")

    # ponytail: bounded gather — 240 rows × OpenAI calls is too slow serial.
    sem = asyncio.Semaphore(args.concurrency)

    async def worker(row):
        async with sem:
            try:
                return await _score_row(row, settings, args.k, args.retrieval_only, args.label)
            except Exception as e:  # one bad row shouldn't sink the whole run
                return {**_row_identity(row), "error": str(e), "recall_at_k": 0.0, "mrr": 0.0}

    results = await asyncio.gather(*(worker(r) for r in gold))
    errors = [r for r in results if "error" in r]

    agg = _aggregate(results)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    git = _git_commit()
    run_dir = _EVAL_DIR / "runs" / (f"{ts}_{args.label}" if args.label else ts)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results)
    )
    config = {
        "embedding_backend": settings.embedding_backend,
        "embedding_dimensions": settings.embedding_dimensions,
        "llm_backend": settings.llm_backend,
        "hybrid_retrieval": settings.hybrid_retrieval,
        "beam_queries": settings.beam_queries,
        "rag_top_k": settings.rag_top_k,
        "rrf_k": settings.rrf_k,
        "max_cosine_distance": settings.max_cosine_distance,
        "agentic_mode": settings.agentic_mode,
    }
    run_id = {"ts": ts, "label": args.label, "git": git, "k": args.k,
              "retrieval_only": args.retrieval_only, "config": config}
    summary = {**run_id, "n_errors": len(errors), "metrics": agg}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    _log_mlflow(summary)

    # append the trend ledger
    hist_path = _EVAL_DIR / "history.jsonl"
    hist_row = {**run_id, "n": agg["n"], **agg["overall"]}
    with hist_path.open("a") as f:
        f.write(json.dumps(hist_row, ensure_ascii=False) + "\n")

    # Traces export on a background queue — without this the process can exit first.
    mlflow.flush_trace_async_logging()

    if errors:
        print(f"\n  {len(errors)} row(s) errored, e.g.: {errors[0].get('error')}")
    _print_summary(agg, hist_path)
    print(f"\nwrote {run_dir}")


if __name__ == "__main__":
    asyncio.run(main())
