"""Thin wrapper around the Gemini API: model fallback, retries, structured output, file cleanup."""
from __future__ import annotations

import logging
import os
import time

from google import genai
from google.genai import errors, types

log = logging.getLogger("classq.gemini")

DEFAULT_MODELS = ("gemini-3.5-flash,gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,"
                  "gemini-3.5-flash-lite,gemini-3.1-flash-lite")


def models() -> list[str]:
    return [m.strip() for m in os.getenv("GEMINI_MODELS", DEFAULT_MODELS).split(",") if m.strip()]


def has_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY"))


_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def generate(contents, schema=None, temperature: float = 0.2, system: str | None = None):
    """Call Gemini, trying each configured model; retry transient overload/rate-limit errors.

    Returns the parsed pydantic object when `schema` is given, else the text.
    """
    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system,
        response_mime_type="application/json" if schema else None,
        response_schema=schema,
    )
    last_err: Exception | None = None
    for model in models():
        for attempt in range(3):
            t0 = time.time()
            try:
                resp = client().models.generate_content(model=model, contents=contents, config=config)
                log.info("gemini %s ok in %.0fs", model, time.time() - t0)
                if schema is None:
                    return resp.text
                if resp.parsed is not None:
                    return resp.parsed
                return schema.model_validate_json(resp.text)
            except errors.APIError as e:
                last_err = e
                code = getattr(e, "code", None)
                log.warning("gemini %s error %s after %.0fs", model, code, time.time() - t0)
                if code == 429 and "per day" in str(e).lower():
                    break  # daily quota used up for this model -> next model
                if code in (429, 500, 503, 504):
                    time.sleep(4 * (attempt + 1))
                    continue
                if code == 404:
                    break  # model not available for this key -> next model
                raise
            except Exception as e:  # malformed JSON etc. -> retry once, then next model
                last_err = e
                if attempt >= 1:
                    break
    raise RuntimeError(f"All Gemini models failed: {last_err}")


def upload(path: str, mime_type: str):
    """Upload a file to the Gemini Files API and wait until it is ready."""
    f = client().files.upload(file=path, config={"mime_type": mime_type})
    for _ in range(60):
        if f.state is None or f.state.name == "ACTIVE":
            return f
        if f.state.name == "FAILED":
            raise RuntimeError("Gemini could not process the uploaded file")
        time.sleep(2)
        f = client().files.get(name=f.name)
    return f


def delete(f) -> None:
    try:
        client().files.delete(name=f.name)
    except Exception:
        pass
