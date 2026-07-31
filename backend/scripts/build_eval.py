#!/usr/bin/env python3
"""Build a retrieval-eval gold set from the HF Indian-Legal-QA-BNS-BNSS-BSA dataset.

Joins each gold (act, section) question to the chunk(s) in *this* corpus that
contain that section's body text, so retrieval can be scored with Recall@k / MRR.

Why locate chunks by header text instead of the `section_number` column:
the MHA bare-act PDFs render sections as "100.Whoever causes death..." (number
+ body, the title is a dropped margin note), so the ingest section-parser tags
almost nothing. Searching chunk text for a line-start "<num>." header locates
100% of sampled sections deterministically — independent of that parser.

Usage (run as a module from backend/):
    python -m scripts.build_eval                       # default: 16 rows / (act,qtype)
    python -m scripts.build_eval --per-bucket 20
    python -m scripts.build_eval --src /tmp/legal_qa.jsonl --out ../data/eval/gold.jsonl
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent.parent
_PROJECT_ROOT = _BACKEND_DIR.parent
sys.path.insert(0, str(_BACKEND_DIR))

from sqlalchemy import create_engine, text  # noqa: E402

from app.config import get_settings  # noqa: E402

# HF act label -> ingested filename in this corpus.
_ACT_TO_FILENAME = {
    "BNS 2023": "BNS_2023.pdf",
    "BNSS 2023": "BNSS_2023.pdf",
    "BSA 2023": "BSA_2023.pdf",
}
# definitional_section is excluded: 100% of those questions name their own
# section number ("How does Section 100 define..."), which trivially inflates
# sparse/keyword retrieval. The other five types are kept.
_KEEP_TYPES = ["definitional_topic", "scenario", "elements", "exceptions", "consequence"]


def _header_re(num: str) -> re.Pattern[str]:
    """Line-start '<num>.' header, tolerant of the PDF's stray spaces."""
    return re.compile(r"(?m)^\s*" + re.escape(num) + r"\s*\.\s*[A-Z(]")


def _load_corpus(engine) -> tuple[dict[str, str], dict[str, list[tuple[str, str]]]]:
    """Return (act -> document_id, act -> [(chunk_id, text), ...] in chunk order)."""
    with engine.connect() as conn:
        fn_to_id = {
            fn: str(cid)
            for cid, fn in conn.execute(text("SELECT id, filename FROM documents")).all()
        }
        act_to_docid: dict[str, str] = {}
        chunks: dict[str, list[tuple[str, str]]] = {}
        for act, fn in _ACT_TO_FILENAME.items():
            if fn not in fn_to_id:
                raise SystemExit(f"'{fn}' not ingested — run scripts.ingest_local first.")
            did = fn_to_id[fn]
            act_to_docid[act] = did
            rows = conn.execute(
                text("SELECT id, text FROM chunks WHERE document_id=:d ORDER BY chunk_index"),
                {"d": did},
            ).all()
            chunks[act] = [(str(i), t) for i, t in rows]
    return act_to_docid, chunks


def _locate(chunks: list[tuple[str, str]], num: str) -> list[str]:
    """Chunk ids whose text contains the section-<num> body header."""
    pat = _header_re(num)
    return [cid for cid, t in chunks if pat.search(t)]


def _names_section(question: str, num: str) -> bool:
    """True if the question hands the answer over by naming its own section number."""
    return bool(re.search(r"[Ss]ection\s+" + re.escape(num) + r"\b", question))


def _selfcheck() -> None:
    """Cheap guard on the two regexes everything else depends on."""
    body = [("c1", "…prescribed.\n100. Whoever causes death by\n"), ("c2", "see section 100 above")]
    assert _locate(body, "100") == ["c1"], "header regex must not match cross-references"
    assert _locate(body, "10") == [], "header regex must not match a number prefix"
    assert _names_section("What does Section 100 cover?", "100")
    assert not _names_section("When is causing death not murder?", "100")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/tmp/legal_qa.jsonl",
                    help="HF combined jsonl (bns_bnss_bsa_combined_legal_qa.jsonl)")
    ap.add_argument("--out", default=str(_PROJECT_ROOT / "data" / "eval" / "gold.jsonl"))
    ap.add_argument("--per-bucket", type=int, default=16,
                    help="rows sampled per (act, question_type) bucket")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    _selfcheck()
    random.seed(args.seed)
    rows = [json.loads(l) for l in Path(args.src).read_text().splitlines() if l.strip()]

    settings = get_settings()
    engine = create_engine(settings.database_url_sync)
    act_to_docid, chunks = _load_corpus(engine)

    # bucket rows by (act, question_type), keeping only kept types
    buckets: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        if r["question_type"] in _KEEP_TYPES and r["act"] in _ACT_TO_FILENAME:
            buckets[(r["act"], r["question_type"])].append(r)

    gold: list[dict] = []
    unlocated = 0
    for (act, qt), rs in sorted(buckets.items()):
        for r in random.sample(rs, min(args.per_bucket, len(rs))):
            sec = str(r["section_number"])
            relevant = _locate(chunks[act], sec)
            if not relevant:
                unlocated += 1
                continue
            gold.append({
                "id": f"{act.replace(' ', '')}_{sec}_{qt}",
                "question": r["question"],
                "act": act,
                "section_number": sec,
                "section_title": r["section_title"],
                "question_type": qt,
                "reference_answer": r["answer"],
                "document_id": act_to_docid[act],
                "relevant_chunk_ids": relevant,
                "question_names_section": _names_section(r["question"], sec),
            })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for g in gold:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    by_act = collections.Counter(g["act"] for g in gold)
    by_qt = collections.Counter(g["question_type"] for g in gold)
    multi = sum(1 for g in gold if len(g["relevant_chunk_ids"]) > 1)
    leak = sum(1 for g in gold if g["question_names_section"])
    print(f"wrote {len(gold)} gold rows -> {out}")
    print(f"  by act:  {dict(by_act)}")
    print(f"  by type: {dict(by_qt)}")
    print(f"  multi-chunk-relevant: {multi}   questions naming their section: {leak}")
    if unlocated:
        print(f"  WARNING: {unlocated} sampled sections could not be located in the corpus")


if __name__ == "__main__":
    main()
