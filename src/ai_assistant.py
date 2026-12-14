import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping


class GeminiAPIError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


MODEL_FALLBACKS = ("gemini-3.5-flash-lite", "gemini-3.8-flash")


def resolve_api_key(
    secrets: Mapping[str, str], environment: Mapping[str, str]
) -> str:
    return secrets.get("GOOGLE_API_KEY", "") or environment.get("GOOGLE_API_KEY", "")


def _request_content(request: urllib.request.Request, api_key: str) -> dict:
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            error_body = json.loads(error.read().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            error_body = {}
        api_error = error_body.get("error", {}) if isinstance(error_body, dict) else {}
        details = api_error.get("message") if isinstance(api_error, dict) else None
        if isinstance(details, str):
            details = details.replace(api_key, "[redacted]")
        else:
            details = "Check the API key, model availability, and service settings."
        raise GeminiAPIError(
            f"Gemini returned HTTP {error.code}: {details}",
            status_code=error.code,
        ) from error
    except urllib.error.URLError as error:
        raise GeminiAPIError(
            "Could not connect to Gemini. Check your network connection and try again."
        ) from error
    except TimeoutError as error:
        raise GeminiAPIError("The Gemini request timed out. Try again.") from error
    except json.JSONDecodeError as error:
        raise GeminiAPIError("Gemini returned an unreadable response.") from error

    if not isinstance(result, dict):
        raise GeminiAPIError("Gemini returned an unreadable response.")
    return result


def generate_reply(api_key: str, history: list[dict], context: dict) -> str:
    if not api_key:
        raise GeminiAPIError(
            "Set GOOGLE_API_KEY in Streamlit secrets or as an environment variable."
        )
    if not history:
        raise ValueError("Conversation history cannot be empty.")

    contents = []
    for message in history[-12:]:
        role = message.get("role")
        text = message.get("content")
        if role not in ("user", "assistant") or not isinstance(text, str) or not text.strip():
            raise ValueError("Conversation messages must have a role and non-empty text.")
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": [{"text": text}],
        })

    payload = {
        "system_instruction": {
            "parts": [{
                "text": (
                    "You are NERO's inventory analytics assistant. Explain results in "
                    "plain language, ground project-specific claims only in the supplied "
                    "project context, distinguish observed facts from suggestions, and "
                    "call out limitations that matter. Do not present model scores as "
                    "guaranteed outcomes or calibrated probabilities. You may answer "
                    "general questions, but make clear when they are outside the project "
                    "data. Project context:\n"
                    + json.dumps(context, ensure_ascii=True, sort_keys=True)
                )
            }]
        },
        "contents": contents,
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 768},
    }
    request_body = json.dumps(payload).encode("utf-8")
    result = None
    for model_index, model in enumerate(MODEL_FALLBACKS):
        attempts = 2 if model_index == 0 else 1
        for attempt in range(attempts):
            request = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                data=request_body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                method="POST",
            )
            try:
                result = _request_content(request, api_key)
                break
            except GeminiAPIError as error:
                if error.status_code != 503:
                    raise
                if attempt < attempts - 1:
                    time.sleep(1)
                    continue
                if model_index == len(MODEL_FALLBACKS) - 1:
                    raise GeminiAPIError(
                        f"{error} Retried and tried an alternate model; try again later.",
                        status_code=503,
                    ) from error
        if result is not None:
            break
    if result is None:
        raise GeminiAPIError("Gemini could not complete the request.")

    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise GeminiAPIError("Gemini did not return a response. Try rephrasing your request.")
    candidate = candidates[0]
    if not isinstance(candidate, dict):
        raise GeminiAPIError("Gemini returned an unreadable response.")
    content = candidate.get("content")
    if not isinstance(content, dict):
        raise GeminiAPIError("Gemini returned no text. Try rephrasing your request.")
    parts = content.get("parts", [])
    if not isinstance(parts, list):
        raise GeminiAPIError("Gemini returned an unreadable response.")
    answer = "\n".join(
        part["text"] for part in parts
        if isinstance(part, dict) and isinstance(part.get("text"), str)
    ).strip()
    if not answer:
        raise GeminiAPIError("Gemini returned no text. Try rephrasing your request.")
    return answer
