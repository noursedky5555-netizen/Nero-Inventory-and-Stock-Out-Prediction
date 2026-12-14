import json
from unittest.mock import patch

import pytest

from src.ai_assistant import GeminiAPIError, generate_reply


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
    assert "stockout_recall" in request_payload["system_instruction"]["parts"][0]["text"]


def test_generate_reply_requires_an_api_key():
    with pytest.raises(GeminiAPIError, match="GOOGLE_API_KEY"):
        generate_reply("", [{"role": "user", "content": "Explain this."}], {})
