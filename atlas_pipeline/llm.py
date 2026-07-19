"""
OpenAI-compatible chat client for the atlas pipeline. One function, two roles:

    role="reasoning" -> DeepSeek (cloud)   env: DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    role="local"     -> gpt-oss via Ollama  env: OLLAMA_BASE_URL, OLLAMA_MODEL

Both speak POST {base}/chat/completions with an identical body, so routing between
the cloud reasoning model and the local model is a base_url + model-name swap —
nothing else in the pipeline changes. Stdlib only (urllib); no openai package.

Routing convention for this project:
    reasoning (search, metadata extraction, hard ontology calls) -> DeepSeek
    local     (bulk / mechanical decisions inside download+assembly) -> gpt-oss-20b
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

# Reuse the harmonization agent's stdlib .env loader (no python-dotenv dependency).
_HA = Path(__file__).resolve().parent.parent / "harmonization_agent"
if str(_HA) not in sys.path:
    sys.path.insert(0, str(_HA))
try:
    from harmonize_agent import load_env_file  # noqa: E402
except Exception:  # pragma: no cover - harmonization agent optional at import time
    def load_env_file(path=None):  # type: ignore
        """Fallback: minimal KEY=VALUE .env loader if harmonize_agent is unavailable."""
        for p in ([Path(path)] if path else [Path.cwd() / ".env"]):
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        os.environ.setdefault(k.strip(), v.strip())


def endpoint(role: str = "reasoning"):
    """Resolve (base_url, model, headers, available) for a role from the environment."""
    role = (role or "reasoning").lower()
    if role in ("reasoning", "deepseek", "cloud"):
        key = os.environ.get("DEEPSEEK_API_KEY")
        base = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
        model = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return base, model, headers, bool(key)
    # local: gpt-oss via Ollama's OpenAI-compatible endpoint (no API key needed).
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = os.environ.get("OLLAMA_MODEL", "gpt-oss:20b")
    return base, model, {"Content-Type": "application/json"}, True


def chat(messages, role="reasoning", *, json_mode=True, temperature=0,
         timeout=120, model=None):
    """Return the assistant message text, or None if the role is unavailable/errored.

    Callers should treat None as 'model unavailable' and fall back to a
    deterministic path (mock) — the whole pipeline stays runnable with no keys."""
    base, mdl, headers, available = endpoint(role)
    if not available:
        return None
    body = {"model": model or mdl, "messages": messages,
            "temperature": temperature, "stream": False}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers, method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:200]
        print(f"   [llm {role} HTTP {e.code}: {detail}]")
    except Exception as e:  # network down, Ollama not running, malformed reply
        print(f"   [llm {role} error: {e}]")
    return None


def chat_json(messages, role="reasoning", **kw):
    """chat() + tolerant JSON parse. Local models sometimes wrap JSON in prose or
    ```fences; recover the first {...} block if a strict parse fails."""
    txt = chat(messages, role=role, json_mode=True, **kw)
    if not txt:
        return None
    try:
        return json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None


def available(role="reasoning") -> bool:
    """True if the role can be called (key present / local endpoint configured)."""
    return endpoint(role)[3]


_trust_done = False
_trust_warned = False


def use_system_trust():
    """Route HTTPS verification through the OS trust store (macOS keychain / Windows
    cert store). Fixes 'SSL: CERTIFICATE_VERIFY_FAILED - self-signed certificate in
    certificate chain' on machines behind a TLS-inspecting corporate proxy, whose root
    CA the OS trusts but Python's bundled certifi does not. No-op (returns False) if the
    `truststore` package isn't installed, so the pipeline still runs off-proxy."""
    global _trust_done, _trust_warned
    if _trust_done:
        return True
    try:
        import truststore
        truststore.inject_into_ssl()
        _trust_done = True
        return True
    except ModuleNotFoundError:
        if not _trust_warned:
            _trust_warned = True
            print("   [note] `truststore` not installed in this Python; using default certs. "
                  "If HTTPS fails behind a corporate TLS proxy, run: python3 -m pip install truststore",
                  file=sys.stderr)
        return False
    except Exception:
        return False
