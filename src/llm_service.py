"""Google Gemini LLM service using the official google-genai SDK."""

from __future__ import annotations

import json
import time
from typing import Any, Optional

from google import genai
from google.genai import types

from config.settings import Settings, get_settings
from models.schemas import QuizPayload

SYSTEM_INSTRUCTION = (
    "You are IntelliQuiz AI, an expert educational assessment generator. "
    "Generate strictly grounded, unambiguous multiple-choice questions using ONLY "
    "the supplied PDF context excerpts. Do not use external knowledge. "
    "Output valid JSON matching the requested schema with no conversational text."
)


class LLMServiceError(Exception):
    """Base error for Gemini API issues with a safe user-facing message."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.user_message = message


class LLMResponseFormatError(LLMServiceError):
    """Raised when Gemini returns malformed or unparseable JSON."""


class GeminiLLMService:
    """Handles structured quiz generation calls to Google Gemini with retries."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client: Optional[genai.Client] = None

    def _ensure_client(self) -> genai.Client:
        api_key = (self.settings.gemini_api_key or "").strip()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise LLMServiceError(
                "Gemini API key is not configured. Add GEMINI_API_KEY to your .env file."
            )
        if self._client is None:
            timeout_ms = int(self.settings.llm_timeout_seconds * 1000)
            self._client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._client

    def generate_quiz_payload(
        self,
        prompt: str,
        max_api_retries: int = 3,
    ) -> dict[str, Any]:
        """Call Gemini to generate structured MCQ JSON with rate-limit backoff."""
        client = self._ensure_client()
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            response_mime_type="application/json",
            response_schema=QuizPayload,
            temperature=0.3,
        )

        last_error: Optional[Exception] = None
        for attempt in range(1, max_api_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=prompt,
                    config=config,
                )
                return self._parse_response(response)
            except LLMResponseFormatError:
                raise
            except Exception as exc:
                last_error = exc
                err_text = str(exc).lower()

                # Fail fast on authentication / invalid credential errors
                if any(
                    token in err_text
                    for token in ("api_key_invalid", "api key not valid", "unauthorized", "401", "403")
                ):
                    raise LLMServiceError(
                        "Invalid Gemini API credentials. Please check GEMINI_API_KEY in your .env file."
                    ) from exc

                # Retry transient rate-limit, timeout, or 5xx errors
                is_transient = any(
                    token in err_text
                    for token in ("429", "resource_exhausted", "rate limit", "timeout", "timed out", "503", "500")
                )
                if is_transient and attempt < max_api_retries:
                    time.sleep(min(2 ** attempt, 8))
                    continue
                break

        err_msg = str(last_error).lower() if last_error else ""
        if "429" in err_msg or "resource_exhausted" in err_msg or "rate" in err_msg:
            raise LLMServiceError(
                "Gemini API rate limit reached. Please wait a moment and try again."
            ) from last_error
        if "timeout" in err_msg or "timed out" in err_msg:
            raise LLMServiceError(
                "Gemini API request timed out. Please try generating the quiz again."
            ) from last_error
        raise LLMServiceError(
            "Unable to generate questions from Gemini right now. Please verify your API key and network."
        ) from last_error

    @staticmethod
    def _parse_response(response: Any) -> dict[str, Any]:
        """Extract a JSON dictionary from the google-genai response object."""
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            if hasattr(parsed, "model_dump"):
                return parsed.model_dump()
            if isinstance(parsed, dict):
                return parsed

        raw_text = getattr(response, "text", None)
        if not raw_text or not str(raw_text).strip():
            raise LLMResponseFormatError("Gemini returned an empty response.")

        cleaned = str(raw_text).strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMResponseFormatError(
                "Gemini returned malformed JSON that could not be parsed."
            ) from exc

        if not isinstance(data, dict):
            raise LLMResponseFormatError("Expected a JSON object containing 'questions'.")
        return data
