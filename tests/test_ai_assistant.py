import io
import json
import urllib.error
from unittest.mock import patch

import pytest

from src.ai_assistant import GeminiAPIError, generate_reply, resolve_api_key


def test_resolve_api_key_prefers_streamlit_secret_and_falls_back_to_environment():
    assert resolve_api_key(
        {"GOOGLE_API_KEY": "secret-key"},
        {"GOOGLE_API_KEY": "environment-key"},
    ) == "secret-key"
    assert resolve_api_key({}, {"GOOGLE_API_KEY": "environment-key"}) == "environment-key"


def test_generate_reply_uses_project_context_and_api_key_header():
    response_body = {
        "candidates": [{
            "content": {"parts": [{"text": "The recall is high, but review precision."}]}
        }]
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(response_body).encode("utf-8")

    with patch("src.ai_assistant.urllib.request.urlopen", return_value=Response()) as urlopen:
        answer = generate_reply(
            "test-key",
            [{"role": "user", "content": "Explain these results."}],
            {"stockout_recall": 1.0},
        )

    request = urlopen.call_args.args[0]
    request_payload = json.loads(request.data)
    assert answer == "The recall is high, but review precision."
    assert request.get_header("X-goog-api-key") == "test-key"
    assert "test-key" not in request.full_url
    assert request.full_url.endswith("gemini-3.5-flash-lite:generateContent")
    assert "stockout_recall" in request_payload["system_instruction"]["parts"][0]["text"]


def test_generate_reply_includes_safe_gemini_error_details():
    response_body = json.dumps({
        "error": {"message": "Resource missing for test-key"}
    }).encode("utf-8")
    error = urllib.error.HTTPError(
        "https://generativelanguage.googleapis.com/",
        404,
        "Not Found",
        {},
        io.BytesIO(response_body),
    )
    with patch("src.ai_assistant.urllib.request.urlopen", side_effect=error):
        with pytest.raises(GeminiAPIError, match=r"Resource missing for \[redacted\]"):
            generate_reply(
                "test-key",
                [{"role": "user", "content": "Explain these results."}],
                {},
            )


def test_generate_reply_retries_503_then_uses_fallback_model():
    response_body = {
        "candidates": [{
            "content": {"parts": [{"text": "Fallback model response."}]}
        }]
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(response_body).encode("utf-8")

    def overloaded_error():
        return urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/",
            503,
            "Unavailable",
            {},
            io.BytesIO(b'{"error":{"message":"High demand"}}'),
        )

    with (
        patch(
            "src.ai_assistant.urllib.request.urlopen",
            side_effect=[overloaded_error(), overloaded_error(), Response()],
        ) as urlopen,
        patch("src.ai_assistant.time.sleep") as sleep,
    ):
        answer = generate_reply(
            "test-key",
            [{"role": "user", "content": "Explain these results."}],
            {},
        )

    requested_urls = [call.args[0].full_url for call in urlopen.call_args_list]
    assert answer == "Fallback model response."
    assert requested_urls[0].endswith("gemini-3.5-flash-lite:generateContent")
    assert requested_urls[1] == requested_urls[0]
    assert requested_urls[2].endswith("gemini-3.8-flash:generateContent")
    sleep.assert_called_once_with(1)


def test_generate_reply_requires_an_api_key():
    with pytest.raises(GeminiAPIError, match="GOOGLE_API_KEY"):
        generate_reply("", [{"role": "user", "content": "Explain this."}], {})
