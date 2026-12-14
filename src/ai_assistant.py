import json
import urllib.error
import urllib.request


class GeminiAPIError(RuntimeError):
    pass


def generate_reply(api_key: str, history: list[dict], context: dict) -> str:
    if not api_key:
        raise GeminiAPIError(
            "Set the GOOGLE_API_KEY environment variable to enable the AI assistant."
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
    request = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.5-flash:generateContent",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise GeminiAPIError(
            f"Gemini returned HTTP {error.code}. Check the API key and service availability."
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
