"""Minimal Ollama HTTP client — the default local model backend.

Stdlib-only on purpose: the base install stays pure-Python (ADR 0001), and
stage 2 plus corpus diversification share this one client. Alternative
backends (vLLM, Bedrock) implement the same ``generate`` shape later.
"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

#: the stage-2 and ``synth --diversify`` model (docs/decisions/0003-stage2-default-model.md)
DEFAULT_MODEL = "phi4:14b"
DEFAULT_HOST = "http://localhost:11434"


@dataclass(frozen=True)
class GenerationInfo:
    """What the server reported about one completion: counts and a reason, no text.

    Fields are None when the response did not carry them (or carried
    something of the wrong type). ``done_reason`` is ``"length"`` when the
    reply stopped at ``num_predict`` (or the context limit) instead of
    ending on its own. ``prompt_eval_count`` is the number of prompt tokens
    the server evaluated; Ollama cuts a prompt longer than ``num_ctx``
    without an error, so a count near ``num_ctx`` is the only sign of it.
    With a reused prompt cache the count can be lower than the prompt, so
    it is a check, never proof that nothing was cut.
    """

    done_reason: str | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def is_loopback_host(host: str) -> bool:
    """True when the URL ``host`` names this machine: ``localhost`` or a loopback IP.

    Decided from the text alone, with no DNS lookup. Anything else (a LAN
    name, a LAN address, a hosted endpoint) means prompts, which hold the
    note text, leave this machine.
    """
    name = (urllib.parse.urlsplit(host).hostname or "").rstrip(".").lower()
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


class OllamaError(RuntimeError):
    """The Ollama server could not be reached or returned garbage.

    The message (``str``, ``repr``, ``args``) carries only non-sensitive
    facts — failure kind, lengths, status codes, JSON error positions — so
    it is safe for stderr, warnings, and logs. A model reply quotes the
    note, so the raw text never goes into the message.

    ``reply`` is the raw text that failed, when there is one, kept for
    debugging. **It is sensitive** (it may hold PHI from the note): it is
    not part of ``str``/``repr``/``args``, and nothing in localscrub prints
    or logs it.
    """

    def __init__(self, message: str, *, reply: str | None = None) -> None:
        super().__init__(message)
        self.reply = reply


class OllamaClient:
    """Blocking single-prompt completion against a local Ollama server.

    Every prompt carries note text. With a ``host`` that is not loopback
    (see :func:`is_loopback_host`) that text goes over the network to that
    machine, in clear text for ``http://``; the CLI warns about it.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        host: str = DEFAULT_HOST,
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout
        #: what the server reported about the last successful :meth:`generate`
        #: call (None before the first one, and while a call runs or after it failed)
        self.last_info: GenerationInfo | None = None

    def generate(
        self,
        prompt: str,
        *,
        schema: dict[str, object] | None = None,
        seed: int | None = None,
        temperature: float | None = None,
        think: bool = False,
        num_ctx: int | None = None,
        num_predict: int | None = None,
    ) -> str:
        """Return the model's completion; ``schema`` forces JSON output.

        The completion stays a plain ``str`` (so other backends and test
        fakes need only this shape); the server's counts and stop reason for
        it are on :attr:`last_info`.
        """
        self.last_info = None
        payload: dict[str, object] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": think,
        }
        options: dict[str, object] = {}
        if seed is not None:
            options["seed"] = seed
        if temperature is not None:
            options["temperature"] = temperature
        if num_ctx is not None:
            options["num_ctx"] = num_ctx
        if num_predict is not None:
            options["num_predict"] = num_predict
        if options:
            payload["options"] = options
        if schema is not None:
            payload["format"] = schema

        request = urllib.request.Request(
            f"{self.host}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        # Error text below never includes a response body: Ollama error and
        # echo bodies can quote the prompt, i.e. the note.
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            # the HTTPError holds the unread error body; drop it from the chain
            raise OllamaError(
                f"Ollama request to {self.host} failed: HTTP {exc.code} (model {self.model})"
            ) from None
        except (OSError, urllib.error.URLError) as exc:
            # connection-level errors (refused, timeout, DNS) carry no body
            raise OllamaError(f"Ollama request to {self.host} failed: {exc}") from exc
        try:
            data = json.loads(body)
        except json.JSONDecodeError as exc:
            # from None: exc.doc is the whole body
            raise OllamaError(
                f"Ollama response from {self.host} is not JSON: {exc.msg} "
                f"(char {exc.pos} of {len(body)} bytes)"
            ) from None
        except ValueError:  # UnicodeDecodeError; exc.object is the whole body
            raise OllamaError(
                f"Ollama response from {self.host} is not valid text ({len(body)} bytes)"
            ) from None
        if not isinstance(data, dict):
            raise OllamaError(f"unexpected Ollama response shape: JSON {type(data).__name__}")
        reply = data.get("response")
        if not isinstance(reply, str):
            # key names are the server's schema, never values from the note
            raise OllamaError(f"unexpected Ollama response shape: keys {sorted(data)[:8]}")
        reason = data.get("done_reason")
        self.last_info = GenerationInfo(
            done_reason=reason if isinstance(reason, str) else None,
            prompt_eval_count=_count(data.get("prompt_eval_count")),
            eval_count=_count(data.get("eval_count")),
        )
        return reply
