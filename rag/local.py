"""Alternate provider for loopback servers supporting JSON schema completions."""

import json
from urllib.parse import urlsplit
import requests
from .download import CONFIG


class LocalChat:
    version = "local-chat-completions"

    def __init__(self, settings):
        self.url = settings.get(
            "endpoint", "http://127.0.0.1:11434/v1/chat/completions"
        )
        parsed = urlsplit(self.url)
        if (
            parsed.scheme != "http"
            or parsed.hostname != "127.0.0.1"
            or parsed.username
            or parsed.password
        ):
            raise ValueError("Only a loopback server is supported")
        self.settings = settings
        self.session = requests.Session()
        self.session.trust_env = False

    def complete(self, system, payload, schema):
        options = self.settings["options"]
        body = {
            "model": self.settings["model"],
            "seed": CONFIG["seed"],
            "temperature": options["temperature"],
            "max_tokens": options["num_predict"],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload)},
            ],
        }
        response = self.session.post(
            self.url, json=body, timeout=180, allow_redirects=False
        )
        response.raise_for_status()
        raw = response.json()
        try:
            result = json.loads(raw["choices"][0]["message"]["content"])
        except json.JSONDecodeError:
            result = {}
        return result, raw["usage"]["prompt_tokens"], raw["usage"]["completion_tokens"]
