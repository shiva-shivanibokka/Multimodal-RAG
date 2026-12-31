# backend/app/generate/providers.py
import httpx
_OPENAI_COMPAT = {
    "openai": "https://api.openai.com/v1",
    "groq":   "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
}


class ProviderError(Exception):
    """Raised when the LLM provider call fails. ``status_code`` is the HTTP
    status the API route should return (never the api_key, never leaked)."""

    def __init__(self, status_code: int, detail: str):
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


def route_provider(provider: str) -> dict:
    if provider in _OPENAI_COMPAT:
        return {"kind": "openai_compat", "base_url": _OPENAI_COMPAT[provider]}
    if provider == "anthropic":
        return {"kind": "anthropic", "base_url": "https://api.anthropic.com/v1"}
    raise ValueError(f"unsupported provider: {provider}")


def _post(url, headers, payload, timeout):
    """POST to the provider and map failures to ProviderError. Never include
    the request headers (which carry the api_key) in any error message."""
    try:
        r = httpx.post(url, headers=headers, json=payload, timeout=timeout)
        r.raise_for_status()
        return r
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (401, 403):
            raise ProviderError(
                400, "provider rejected the request (check your API key / model name)"
            ) from None
        if 400 <= status < 500:
            raise ProviderError(
                400, "provider rejected the request (check your API key / model name)"
            ) from None
        raise ProviderError(502, "upstream provider error") from None
    except httpx.HTTPError:
        # timeouts, connection errors, etc. -- no response to inspect
        raise ProviderError(502, "upstream provider error") from None


def _parse_json(r):
    """Task 6: guard the JSON parse itself -- a 200 with a non-JSON body
    (e.g. an HTML error page from a misconfigured proxy) would otherwise
    raise an uncaught exception instead of a clean ProviderError."""
    try:
        return r.json()
    except ValueError:
        raise ProviderError(502, "provider returned an unexpected response") from None


def _usage_from(body: dict) -> dict | None:
    """What the provider says this call cost, or None if it did not say.

    Both branches used to read only the reply text and drop the rest of the
    body on the floor, so every request was paid for and none was recorded.
    You cannot reduce a number you are not keeping.

    None means the provider reported nothing. Not zero: a zero here would read
    as a free call and average into any total as though it had been measured.
    Anthropic and the OpenAI-compatible APIs spell the fields the same way
    (`input_tokens`/`output_tokens` and `prompt_tokens`/`completion_tokens`
    respectively), so both spellings are read and normalised.
    """
    usage = body.get("usage")
    if not isinstance(usage, dict) or not usage:
        return None
    def _either(primary: str, fallback: str):
        """Prefer the Anthropic spelling, but a present-and-null is not a value.

        `usage.get(primary, usage.get(fallback))` only falls back when the key
        is ABSENT. A body carrying `input_tokens: null` alongside
        `prompt_tokens: 42` would report nothing at all -- dropping a number
        the provider did report, the one thing this function promises not to
        do. `None` now falls through to the other spelling.
        """
        value = usage.get(primary)
        return usage.get(fallback) if value is None else value

    got = {
        "input_tokens": _either("input_tokens", "prompt_tokens"),
        "output_tokens": _either("output_tokens", "completion_tokens"),
    }
    # A usage object carrying no usable number is no measurement.
    if got["input_tokens"] is None and got["output_tokens"] is None:
        return None
    return got


def generate_with_usage(
    provider, model, api_key, messages, images=None, timeout=120
) -> tuple[str, dict | None]:
    """The reply, and what the provider says it cost.

    `generate` keeps its old signature and returns only the text, so nothing
    that calls it has to change.
    """
    cfg = route_provider(provider)
    if cfg["kind"] == "openai_compat":
        payload = {"model": model, "messages": _attach_images_openai(messages, images)}
        r = _post(f"{cfg['base_url']}/chat/completions",
                  headers={"Authorization": f"Bearer {api_key}"},
                  payload=payload, timeout=timeout)
        body = _parse_json(r)
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ProviderError(502, "provider returned an unexpected response") from None
        return text, _usage_from(body)
    # anthropic
    payload = {"model": model, "max_tokens": 1024,
               "messages": _attach_images_anthropic(messages, images)}
    r = _post(f"{cfg['base_url']}/messages",
              headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
              payload=payload, timeout=timeout)
    body = _parse_json(r)
    try:
        text = "".join(b.get("text", "") for b in body["content"])
    except (KeyError, IndexError, TypeError, AttributeError):
        raise ProviderError(502, "provider returned an unexpected response") from None
    return text, _usage_from(body)


def generate(provider, model, api_key, messages, images=None, timeout=120) -> str:
    text, _ = generate_with_usage(provider, model, api_key, messages, images, timeout)
    return text

def _attach_images_openai(messages, images):
    if not images: return messages
    msgs = [dict(m) for m in messages]
    last = msgs[-1]
    parts = [{"type": "text", "text": last["content"]}]
    parts += [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}} for b in images]
    last["content"] = parts
    return msgs

def _attach_images_anthropic(messages, images):
    if not images: return messages
    msgs = [dict(m) for m in messages]
    last = msgs[-1]
    parts = [{"type": "text", "text": last["content"]}]
    parts += [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b}} for b in images]
    last["content"] = parts
    return msgs
