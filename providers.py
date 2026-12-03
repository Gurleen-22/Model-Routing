"""Model calls and configurable per-answer cost estimates."""

import os
import re
import time
from datetime import datetime, time as wall_time, timedelta
from zoneinfo import ZoneInfo


MODELS = {"gemini": "gemini-3.5-flash-lite", "groq": "openai/gpt-oss-120b"}
LETTERS = "ABCD"
PROTOCOL_VERSION = 7
GEMINI_USD_PER_MILLION = (0.30, 0.03, 2.50)
ANSWER_INSTRUCTION = "Select exactly one option. Reply with only its letter: A, B, C, or D. Do not explain."


def format_question(question, choices):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, choices, strict=True))
    return f"{question}\n{options}"


def parse_answer(raw, choices=None):
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    single = re.fullmatch(r"([A-D])[.)]?|\*\*([A-D])\*\*|`([A-D])`|\"([A-D])\"", raw, re.I)
    if single:
        return next(letter for letter in single.groups() if letter).upper()

    declarations = list(re.finditer(
        r"^[ \t]*(?:the +)?(?:(?:correct|best|final) +)?answer *(?:is +|: *)"
        r"([A-D])(?:[.)][ \t]+([^\n]+)|[.)]?[ \t]*$)",
        raw, re.I | re.M,
    ))
    option_lines = re.findall(r"^[ \t]*([A-D])[.)][ \t]+", raw, re.I | re.M)
    if declarations:
        letters = {match[1].upper() for match in declarations}
        if len(letters) == 1 and not option_lines and all(
            not match[2] or (choices is not None and
                             choices[LETTERS.index(match[1].upper())].strip().rstrip(".")
                             .startswith(match[2].strip().rstrip(".")))
            for match in declarations
        ):
            return letters.pop()
        return None

    # A bare option label in prose can be a list item or a sentence, so
    # require the accompanying text to match the labeled option exactly.
    echo = re.fullmatch(r"([A-D])[.)]\s+([^\n]+)", raw, re.I)
    if echo and choices is not None:
        letter = echo[1].upper()
        if echo[2].strip() == choices[LETTERS.index(letter)].strip():
            return letter
    return None


class GeminiError(RuntimeError):
    def __init__(self, message, status=None, retry_at=None, uncertain=False, latency_s=None, transient=False):
        super().__init__(message)
        self.status = status
        self.retry_at = retry_at
        self.uncertain = uncertain
        self.latency_s = latency_s
        self.transient = transient


def quota_cooldown(error, now):
    payload = error.details or {}
    body = payload.get("error", payload) if isinstance(payload, dict) else {}
    details = body.get("details") or []
    # Structured QuotaFailure fields include quota IDs such as GenerateRequestsPerDay.
    description = (str(details) + " " + str(error.message)).casefold()
    if re.search(r"per[_ -]?day|daily|limit\s*[:=]?\s*0\b", description):
        pacific = ZoneInfo("America/Los_Angeles")
        tomorrow = datetime.fromtimestamp(now, pacific).date() + timedelta(days=1)
        return datetime.combine(tomorrow, wall_time.min, pacific).timestamp(), True
    for detail in details:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith("RetryInfo"):
            match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)s", str(detail.get("retryDelay", "")))
            if match:
                return now + max(1, float(match[1])), False
    return now + 60, False


class Gemini:
    def __init__(self):
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key or key == "your_gemini_key_here":
            raise ValueError("Set GEMINI_API_KEY in .env or the terminal.")
        from google import genai
        from google.genai import types

        self.client = genai.Client(api_key=key, vertexai=False, http_options=types.HttpOptions(
            timeout=60_000, retry_options=types.HttpRetryOptions(attempts=1),
        ))

    def answer(self, question, choices, max_tokens=64):
        import httpx
        from google.genai import errors, types

        prompt = f"Question:\n{format_question(question, choices)}\n\n{ANSWER_INSTRUCTION}"
        start = time.perf_counter()
        try:
            response = self.client.models.generate_content(
                model=MODELS["gemini"], contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0, max_output_tokens=max_tokens,
                ),
            )
        except httpx.TransportError as error:
            raise GeminiError(f"Gemini request outcome is unknown ({type(error).__name__}).",
                              uncertain=True, latency_s=time.perf_counter() - start) from None
        except errors.APIError as error:
            status = error.code
            message = f"Google rejected the Gemini request (HTTP {status})."
            retry_at = None
            if status == 429:
                retry_at, daily = quota_cooldown(error, time.time())
                message += (" Daily or zero quota detected. Check Google AI Studio quota before resuming."
                            if daily else " Check Google AI Studio limits and wait before resuming.")
            raise GeminiError(message, status=status, retry_at=retry_at, transient=status in (500, 503),
                              uncertain=status in (408, 409, 502, 504),
                              latency_s=time.perf_counter() - start) from None

        latency = time.perf_counter() - start
        usage = response.usage_metadata
        candidate = (response.candidates or [None])[0]
        raw = response.text or ""
        if usage is None or usage.prompt_token_count is None:
            raise GeminiError("Gemini returned no input usage. Review the request before retrying.",
                              uncertain=True, latency_s=latency)
        finish = getattr(candidate, "finish_reason", None)
        if finish is None:
            finish = getattr(response.prompt_feedback, "block_reason", None)
        result = {
            "model": MODELS["gemini"], "response_model": response.model_version,
            "response_id": response.response_id, "raw_answer": raw, "answer": parse_answer(raw, choices),
            "finish_reason": str(finish) if finish is not None else None, "latency_s": latency,
            "prompt_tokens": usage.prompt_token_count,
            "completion_tokens": usage.candidates_token_count or 0,
            "thinking_tokens": usage.thoughts_token_count or 0,
            "cached_input_tokens": usage.cached_content_token_count or 0,
        }
        result["estimated_usd"] = estimate_cost("gemini", result)
        return result


class Groq:
    def __init__(self):
        self.key = os.getenv("GROQ_API_KEY", "").strip()
        if not self.key or self.key == "your_groq_key_here":
            raise ValueError("Set GROQ_API_KEY in .env to answer Groq-routed questions with --live.")

    def answer(self, question, choices):
        import httpx

        start = time.perf_counter()
        try:
            response = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": MODELS["groq"], "messages": [
                    {"role": "system", "content": ANSWER_INSTRUCTION},
                    {"role": "user", "content": format_question(question, choices)},
                ], "reasoning_effort": "low", "max_completion_tokens": 768, "temperature": 0},
                timeout=60,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            hint = {401: " Check GROQ_API_KEY.", 429: " Check your Groq quota and retry later."}
            raise RuntimeError(f"Groq rejected the request (HTTP {status}).{hint.get(status, '')}") from None
        except httpx.RequestError:
            raise RuntimeError("The Groq request failed or timed out.") from None

        latency = time.perf_counter() - start
        try:
            data = response.json()
            choice = data["choices"][0]
            raw = choice["message"]["content"] or ""
            usage = data.get("usage") or {}
            result = {
                "model": MODELS["groq"], "raw_answer": raw, "answer": parse_answer(raw, choices),
                "finish_reason": choice.get("finish_reason"), "latency_s": latency,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            }
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("Groq returned an unexpected response.") from None
        result["estimated_usd"] = (
            estimate_cost("groq", result)
            if result["prompt_tokens"] is not None and result["completion_tokens"] is not None else None
        )
        return result


def estimate_cost(provider, result):
    if provider == "gemini":
        standard, cached, output = GEMINI_USD_PER_MILLION
        cached_tokens = result["cached_input_tokens"]
        output_tokens = result["completion_tokens"] + result["thinking_tokens"]
        return ((result["prompt_tokens"] - cached_tokens) * standard + cached_tokens * cached
                + output_tokens * output) / 1_000_000
    # Original experiment's reference prices, separate from a Groq billing record.
    return (result["prompt_tokens"] * 0.15 + result["completion_tokens"] * 0.60) / 1_000_000
