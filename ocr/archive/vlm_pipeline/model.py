#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model.py — THE model swap point for the VLM notice pipeline.

Everything that needs a vision-language model calls exactly one function:

    from vlm_pipeline.model import call_vlm
    text = call_vlm(images, prompt, temperature=0.0)

`images` is a list of PIL.Image (one per page region / page); `prompt` is the
transcription instruction (the CONTRACT, stated as rules). The return value is
the model's raw text. That is the whole interface — swapping Qwen-local for an
API VLM, or pointing at a vLLM server, is a one-place change here (or just env
vars), never a change in the extraction/validation code.

Backends (set VLM_BACKEND)
--------------------------
  qwen-local  (default)  Local Qwen2.5-VL via transformers. Air-gap friendly,
                         reuses the StratEdge GPU stack. Heavy deps, lazy-loaded.
  openai                 Any OpenAI-compatible /chat/completions endpoint that
                         accepts image_url data URIs. Use this for:
                           - a hosted API VLM (set VLM_MODEL=gpt-4o, key, no base url)
                           - a LOCAL Qwen served by vLLM/Ollama (set VLM_BASE_URL
                             to the local server) — keeps the air-gap, OpenAI wire.
  mock                   No model. Returns a canned contract-shaped stub so the
                         rest of the pipeline (rasterize -> md -> docx -> validate)
                         can be wired and tested without a GPU or network.

Environment
-----------
  VLM_BACKEND    qwen-local | openai | mock        (default: qwen-local)
  VLM_MODEL      model id / name                   (default per backend)
  VLM_BASE_URL   OpenAI-compatible base url        (openai backend; optional)
  VLM_API_KEY    api key                           (openai backend; optional)
  VLM_MAX_TOKENS max new tokens                    (default: 4096)
"""

import base64
import io
import os

# Default model ids per backend. Override with VLM_MODEL.
_DEFAULT_MODEL = {
    "qwen-local": "Qwen/Qwen2.5-VL-7B-Instruct",
    "openai": "gpt-4o",
}


# ===========================================================================
#  PUBLIC INTERFACE  (the one function the rest of the pipeline imports)
# ===========================================================================
def call_vlm(images, prompt, temperature=0.0, max_tokens=None, system=None):
    """Run the configured VLM on one or more page images + a text prompt.

    Args:
        images:      list of PIL.Image (or a single PIL.Image). Page order = list order.
        prompt:      the user instruction (the contract, as transcription rules).
        temperature: 0.0 by default — we want a scribe, not a writer.
        max_tokens:  cap on generated tokens (defaults to env VLM_MAX_TOKENS or 4096).
        system:      optional system prompt; backends that lack a system role
                     prepend it to the user prompt.

    Returns:
        The model's raw text output (markdown for the transcription call,
        or JSON for the field-extraction call — that is the caller's prompt).
    """
    if images is None:
        images = []
    if not isinstance(images, (list, tuple)):
        images = [images]
    if max_tokens is None:
        max_tokens = int(os.environ.get("VLM_MAX_TOKENS", "4096"))
    return _get_backend().generate(list(images), prompt, float(temperature),
                                   int(max_tokens), system)


def backend_name():
    """Name of the active backend (for logging / reports)."""
    return (os.environ.get("VLM_BACKEND") or "qwen-local").lower()


def model_name():
    """Resolved model id (for logging / reports)."""
    name = backend_name()
    return os.environ.get("VLM_MODEL") or _DEFAULT_MODEL.get(name, name)


# ===========================================================================
#  BACKEND REGISTRY
# ===========================================================================
_BACKEND = None


def _get_backend():
    """Build (once) and cache the configured backend."""
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    name = backend_name()
    if name == "mock":
        _BACKEND = MockBackend()
    elif name == "openai":
        _BACKEND = OpenAICompatBackend()
    elif name in ("qwen-local", "qwen", "local"):
        _BACKEND = QwenLocalBackend()
    else:
        raise ValueError("Unknown VLM_BACKEND %r (use qwen-local|openai|mock)" % name)
    return _BACKEND


def reset_backend():
    """Drop the cached backend (e.g. after changing env in a test/notebook)."""
    global _BACKEND
    _BACKEND = None


# ===========================================================================
#  BACKEND IMPLEMENTATIONS
#  Each implements .generate(images, prompt, temperature, max_tokens, system) -> str
# ===========================================================================
class QwenLocalBackend:
    """Local Qwen2.5-VL via Hugging Face transformers. Model is loaded lazily on
    first call and kept resident. Honours temperature (greedy at 0.0)."""

    def __init__(self):
        self._model = None
        self._processor = None
        self._model_id = model_name()

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch  # noqa: F401
        from transformers import (AutoProcessor,
                                  Qwen2_5_VLForConditionalGeneration)
        self._processor = AutoProcessor.from_pretrained(self._model_id)
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self._model_id, torch_dtype="auto", device_map="auto")
        self._model.eval()

    def generate(self, images, prompt, temperature, max_tokens, system):
        self._ensure_loaded()
        import torch
        from qwen_vl_utils import process_vision_info

        content = [{"type": "image", "image": img} for img in images]
        content.append({"type": "text", "text": prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(text=[text], images=image_inputs,
                                 videos=video_inputs, padding=True,
                                 return_tensors="pt").to(self._model.device)

        do_sample = temperature and temperature > 0
        gen_kwargs = {"max_new_tokens": max_tokens, "do_sample": bool(do_sample)}
        if do_sample:
            gen_kwargs["temperature"] = temperature
        with torch.no_grad():
            out = self._model.generate(**inputs, **gen_kwargs)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        decoded = self._processor.batch_decode(
            trimmed, skip_special_tokens=True,
            clean_up_tokenization_spaces=False)
        return (decoded[0] if decoded else "").strip()


class OpenAICompatBackend:
    """Any OpenAI-compatible chat-completions endpoint that accepts image_url
    data URIs. Works against the hosted API (gpt-4o) or a local vLLM/Ollama
    server (set VLM_BASE_URL) — the same wire format keeps the air-gap option."""

    def __init__(self):
        from openai import OpenAI
        kwargs = {}
        base = os.environ.get("VLM_BASE_URL")
        key = os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if base:
            kwargs["base_url"] = base
        # local servers often accept any/empty key; pass a placeholder so the
        # client constructs without erroring.
        kwargs["api_key"] = key or "EMPTY"
        self._client = OpenAI(**kwargs)
        self._model_id = model_name()

    def generate(self, images, prompt, temperature, max_tokens, system):
        content = []
        for img in images:
            content.append({"type": "image_url",
                            "image_url": {"url": _data_uri(img)}})
        content.append({"type": "text", "text": prompt})
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        resp = self._client.chat.completions.create(
            model=self._model_id, messages=messages,
            temperature=temperature, max_tokens=max_tokens)
        return (resp.choices[0].message.content or "").strip()


class MockBackend:
    """Deterministic, no-dependency stub. Returns contract-shaped markdown (or a
    JSON stub when the prompt asks for JSON) so the full pipeline runs offline.
    Never use for real output — it invents nothing and transcribes nothing."""

    def generate(self, images, prompt, temperature, max_tokens, system):
        wants_json = "json" in (prompt or "").lower()
        if wants_json:
            return ('{"reference_no": null, "date": null, "entries": [], '
                    '"_mock": true}')
        n = len(images)
        return ("<!-- MOCK VLM OUTPUT — set VLM_BACKEND=qwen-local|openai for "
                "real transcription -->\n\n"
                "# [logo] Mock Notice\n\n"
                "_This is a placeholder produced by the mock backend over "
                "%d page image(s)._\n\n"
                "| No. | ID | Name |\n| --- | --- | --- |\n"
                "| 1 |  |  |\n\n"
                "[signature]\n" % n)


# ===========================================================================
#  HELPERS
# ===========================================================================
def _data_uri(pil_image, fmt="PNG"):
    """Encode a PIL image as a base64 data URI for OpenAI-compatible payloads."""
    buf = io.BytesIO()
    rgb = pil_image.convert("RGB") if pil_image.mode not in ("RGB", "L") else pil_image
    rgb.save(buf, format=fmt)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return "data:image/%s;base64,%s" % (fmt.lower(), b64)
