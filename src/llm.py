from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List

from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - handled at runtime if package missing
    genai = None
    types = None


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class MissingAPIKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY / GOOGLE_API_KEY is not configured."""


def _get_api_key() -> str:
    load_dotenv()
    api_key = (
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    ).strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise MissingAPIKeyError(
            "GEMINI_API_KEY is missing. Set it in your .env file or environment."
        )
    return api_key


class GeminiClient:
    """Wrapper around the Google GenAI SDK for grounded RAG responses."""

    def __init__(self, model_name: str | None = None) -> None:
        if genai is None or types is None:
            raise ImportError(
                "google-genai is not installed. Run: pip install google-genai"
            )
        api_key = _get_api_key()
        self.model_name = (
            model_name or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        ).strip()
        self.client = genai.Client(api_key=api_key)

    
    def generate_grounded_json(
        self,
        system_instruction: str,
        user_prompt: str,
        max_retries: int = 5,
    ) -> Dict[str, Any]:
        """Call Gemini with retries for rate limits and transient errors."""
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema={
                "type": "OBJECT",
                "properties": {
                    "answer": {"type": "STRING"},
                    "article_ids": {
                        "type": "ARRAY",
                        "items": {"type": "STRING"},
                    },
                },
                "required": ["answer", "article_ids"],
            },
        )

        for attempt in range(max_retries):
            try:
                response = self.client.models.generate_content(
                    model=self.model_name,
                    contents=user_prompt,
                    config=config,
                )
                raw = (response.text or "").strip()
                return _parse_json_response(raw)

            except Exception as exc:
                error_text = str(exc).upper()
                is_rate_limit = (
                    "429" in error_text
                    or "RESOURCE_EXHAUSTED" in error_text
                    or "RATE LIMIT" in error_text
                    or "TOO MANY REQUESTS" in error_text
                )

                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Gemini API request failed after {max_retries} attempts: {exc}"
                    ) from exc

                if is_rate_limit:
                    wait_time = min(15 * (2 ** attempt), 120)
                    print(
                        f"Rate limit reached. Waiting {wait_time} seconds "
                        f"(retry {attempt + 1}/{max_retries - 1})...",
                        flush=True,
                    )
                else:
                    wait_time = 3 * (attempt + 1)
                    print(
                        f"Gemini request failed. Retrying in {wait_time} seconds...",
                        flush=True,
                    )

                time.sleep(wait_time)

        raise RuntimeError("Gemini request failed.")


def _parse_json_response(raw: str) -> Dict[str, Any]:
    """Parse JSON from model output, handling optional markdown fences."""
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            answer = str(data.get("answer", "")).strip()
            raw_ids = data.get("article_ids", [])
            if not isinstance(raw_ids, list):
                raw_ids = []
            article_ids: List[str] = [
                str(item).strip() for item in raw_ids if str(item).strip()
            ]
            return {"answer": answer, "article_ids": article_ids}
    except json.JSONDecodeError:
        pass

    return {"answer": raw, "article_ids": []}
