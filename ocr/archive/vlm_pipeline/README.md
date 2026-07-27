# vlm_pipeline

Faithful scanned bilingual **notice → Word** pipeline. One VLM extraction stage,
not three heuristic scripts. The metric is faithfulness — correct reading order,
intact table + numbered list, accurate Hindi+English, no invented signatures —
not pixel-perfect typography.

```
PDF ──▶ page image(s) ──▶ VLM ──▶ structured markdown ──▶ docx ──▶ render-back validation
        rasterize.py      model.py   (CONTRACT.md)        md_to_word.py   validate.py
```

## Status

| Phase | What | State | Where |
|------:|------|-------|-------|
| 0 | Setup & contract | ✅ done | `CONTRACT.md`, `model.py`, `config.py`, `eval/` |
| 1 | PDF → images | ✅ done | `rasterize.py` |
| 2 | VLM extraction (the new `ocr.py`) | ⬜ todo | `extract.py` |
| 3 | Markdown → Word | ⬜ todo | reuse hardened `../md_to_word.py` |
| 4 | Validation loop | ⬜ todo | `validate.py` |

`docling_to_word.py` is retired by this pipeline. `md_to_word.py` survives as the
Phase-3 renderer.

## The two anchors

- **`CONTRACT.md`** — the exact markdown/JSON shape "good" means. The Phase-2
  prompt and the Phase-4 validator both reference it. Change it there first.
- **`model.py` → `call_vlm(images, prompt)`** — the single model swap point.
  Default `qwen-local` (air-gap Qwen2.5-VL-7B); swap to a hosted/served VLM with
  env vars only, no code change in the pipeline.

## Quickstart (Phase 1, runnable today)

```bash
pip install pymupdf pillow

# render a scanned notice to one PNG per page at 300 DPI
python3 -m vlm_pipeline.rasterize ../samples/CCF_000095.pdf

# smoke-test the model swap point without a GPU
VLM_BACKEND=mock python3 -c "
from vlm_pipeline import load_page_images, call_vlm, model_name
imgs = load_page_images('../samples/CCF_000095.pdf', dpi=300)
print('pages:', len(imgs), '| model:', model_name())
print(call_vlm(imgs, 'Transcribe to markdown per the contract.'))
"
```

Run from the `ocr/` directory (so `vlm_pipeline` is importable), or add `ocr/`
to `PYTHONPATH`.

## Backend selection (env)

| var | values | default |
|-----|--------|---------|
| `VLM_BACKEND` | `qwen-local` · `openai` · `mock` | `qwen-local` |
| `VLM_MODEL` | model id | per-backend |
| `VLM_BASE_URL` | OpenAI-compatible base url (local vLLM/Ollama) | — |
| `VLM_API_KEY` | api key | — |
| `VLM_MAX_TOKENS` | max new tokens | `4096` |
