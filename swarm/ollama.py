"""Local-model adapter: talk to Ollama on the Spark over stdlib urllib.

Local only. The default endpoint is local Ollama
(``http://127.0.0.1:11434``). No cloud, no extra dependencies.

This module is the production wiring for :class:`swarm.agents.
ModelBackedAgent`; the demo and tests never call it (they use
deterministic stubs, so the project works and is tested with no model
running). If Ollama is down, :func:`ollama_generate` raises
:class:`swarm.errors.OllamaError` and the supervisor treats that like
any other agent failure: retry, replace, escalate.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from .errors import OllamaError

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"


def ollama_generate(endpoint: str, model: str, prompt: str,
                    timeout: float = 120.0,
                    keep_alive=None) -> str:
    """One non-streaming ``/api/generate`` call. Returns the reply text.

    ``keep_alive`` is passed through to Ollama when given (0 unloads the
    model as soon as the call returns). Sequential swarm stages load
    different models (coder 32 GB, reviewer 19 GB) that cannot both stay
    resident in the free memory, so live runs pass ``keep_alive=0``,
    the pattern the autonomous coding loop already proved.
    """
    url = endpoint.rstrip("/") + "/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    if keep_alive is not None:
        payload["keep_alive"] = keep_alive
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode())
    except urllib.error.URLError as exc:
        raise OllamaError(f"Ollama at {endpoint} unreachable: {exc}") from exc
    except (json.JSONDecodeError, KeyError) as exc:
        raise OllamaError(f"Ollama at {endpoint} returned bad data: {exc}") from exc
    return payload.get("response", "")
