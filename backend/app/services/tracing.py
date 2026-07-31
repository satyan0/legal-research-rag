"""MLflow tracing: setup + the span-attribute contract that unlocks token/cost.

One trace per query, eval row, or ingested document. MLflow computes token totals and
USD cost itself — but only from the exact attribute keys set in `set_llm_usage`. Get
them wrong and every cost silently reads $0, which is why they live in one place.

Browse (from the repo root):
    mlflow ui --backend-store-uri sqlite:///data/eval/mlflow.db
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
from mlflow.entities import Document
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey

from app.config import Settings

logger = logging.getLogger(__name__)

# Same store the eval runs already write to, so one `mlflow ui` shows both.
_DEFAULT_DB = Path(__file__).resolve().parents[3] / "data" / "eval" / "mlflow.db"


def init_tracing(settings: Settings, experiment: str | None = None) -> None:
    """Point MLflow at the trace store. Called once from the API lifespan and each script."""
    if not settings.tracing_enabled:
        mlflow.tracing.disable()
        logger.info("tracing: disabled (TRACING_ENABLED=false)")
        return

    uri = settings.mlflow_tracking_uri or f"sqlite:///{_DEFAULT_DB}"
    if uri.startswith("sqlite:///"):
        Path(uri[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)
    experiment = experiment or settings.mlflow_experiment
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    logger.info("tracing: mlflow → %s (experiment=%s)", uri, experiment)


def set_llm_usage(span: Any, model: str, usage: dict[str, Any] | None, provider: str = "openai") -> None:
    """Attach model + token usage to an LLM span so MLflow can price the call.

    OpenAI reports prompt/completion; MLflow's cost lookup wants input/output. All three
    attributes are required — miss one and the trace's cost stays $0 with no error.
    Mock/vertex backends report no usage at all, hence the no-op.
    """
    if not usage:
        return
    tok_in = usage.get("prompt_tokens", 0)
    tok_out = usage.get("completion_tokens", 0)
    span.set_attributes({
        SpanAttributeKey.MODEL: model,
        SpanAttributeKey.MODEL_PROVIDER: provider,
        SpanAttributeKey.CHAT_USAGE: {
            TokenUsageKey.INPUT_TOKENS: tok_in,
            TokenUsageKey.OUTPUT_TOKENS: tok_out,
            TokenUsageKey.TOTAL_TOKENS: usage.get("total_tokens", tok_in + tok_out),
        },
    })


def chunk_documents(retrieved: list[tuple[Any, float, float | None]]) -> list[Document]:
    """Retrieved chunks in the shape MLflow's UI renders as retriever output."""
    return [
        Document(
            id=str(c.id),
            page_content=c.text,
            metadata={
                "document_id": str(c.document_id),
                "pages": f"{c.page_start}-{c.page_end}",
                "act_name": c.act_name,
                "section_number": c.section_number,
                "rrf_score": round(score, 5),
                "cosine_distance": round(cos, 4) if cos is not None else None,
            },
        )
        for c, score, cos in retrieved
    ]


# ── Self-check ────────────────────────────────────────────────────────────────
# Run with: python -m app.services.tracing

if __name__ == "__main__":
    from mlflow.tracing.utils import calculate_cost_by_model_and_token_usage as _price

    class _FakeSpan:
        def __init__(self):
            self.attrs: dict[str, Any] = {}

        def set_attributes(self, d):
            self.attrs.update(d)

    span = _FakeSpan()
    set_llm_usage(span, "gpt-4o-mini", {"prompt_tokens": 100, "completion_tokens": 20})
    assert span.attrs[SpanAttributeKey.MODEL] == "gpt-4o-mini"
    usage = span.attrs[SpanAttributeKey.CHAT_USAGE]
    assert usage == {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}, usage

    # The contract that actually matters: these attributes must price to non-zero USD.
    assert _price("gpt-4o-mini", usage, "openai")["total_cost"] > 0
    assert _price("text-embedding-3-small", {"input_tokens": 9600, "output_tokens": 0}, "openai")

    empty = _FakeSpan()
    set_llm_usage(empty, "gpt-4o-mini", None)  # mock backend: no usage, must not crash
    assert empty.attrs == {}

    class _FakeChunk:
        id, document_id, page_start, page_end = "c1", "d1", 3, 4
        act_name, section_number, text = "BNS", "103", "Whoever causes death…"

    docs = chunk_documents([(_FakeChunk(), 0.0164, 0.31)])
    assert docs[0].id == "c1" and docs[0].metadata["pages"] == "3-4"
    assert chunk_documents([]) == []
    print("tracing self-check OK")
