"""Language models run in this process: chat, tools, structured output, embeddings and reranking.

>>> import tenslib
>>> model = tenslib.Model("Qwen3-0.6B-Q8_0.gguf")                 # a GGUF file or a Hugging Face directory
>>> model = tenslib.Model.pull("Qwen/Qwen3-0.6B-GGUF:Q8_0")       # or by its name on the Hugging Face Hub
>>> reply = model.chat([{"role": "user", "content": "Hi"}], max_tokens=200)
>>> print(reply.content)
>>> for piece in model.chat("Tell me a story", stream=True):    # a string is one user message
...     print(piece.text, end="")

A request takes what OpenAI's chat completions take, by the same names (``max_tokens``, ``temperature``, ``seed``,
``stop``, ``tools``, ``tool_choice``, ``response_format``, ...), and a reply has OpenAI's fields. The work is done by
the Rust library tenslib, through the engine ``tensrun serve`` uses, with Python's lock let go of meanwhile; one
request runs at a time on a model, and others wait their turn.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any, Literal, overload

from tenslib import _native
from tenslib.errors import RequestError, TenslibError

_native.set_errors(TenslibError, RequestError)

Messages = str | list[dict[str, Any]]


@dataclass(frozen=True)
class Piece:
    """A piece of a reply as it is generated: ``kind`` is ``"answer"``, ``"reasoning"`` or ``"tool_call"``.

    For a tool call, ``text`` is more of its arguments' JSON text, ``index`` its place among the reply's calls, and
    ``id`` and ``name`` are given with its first piece.
    """

    kind: str
    text: str
    index: int | None = None
    id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class Reply:
    """A whole reply: ``content`` (the answer), ``reasoning`` (what a reasoning model thought first, else empty),
    ``tool_calls`` (OpenAI's form: ``{"id", "type": "function", "function": {"name", "arguments"}}``),
    ``finish_reason`` (``"stop"``, ``"length"`` or ``"tool_calls"``), ``usage`` (token counts) and ``timings``."""

    content: str
    reasoning: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def _from_json(cls, text: str) -> Reply:
        data = json.loads(text)
        return cls(
            content=data.get("content") or "",
            reasoning=data.get("reasoning") or "",
            tool_calls=data.get("tool_calls") or [],
            finish_reason=data.get("finish_reason"),
            usage=data.get("usage") or {},
            timings=data.get("timings") or {},
        )


class Stream:
    """A reply as it is generated: iterate it for its ``Piece``s. Once the iteration ends, ``reply`` is the whole
    ``Reply`` (its tool calls whole, its token counts). Leaving the loop early, ``close()``, or the end of a ``with``
    block stops the generation."""

    def __init__(self, native: Any) -> None:
        self._native = native
        self.reply: Reply | None = None

    def __iter__(self) -> Iterator[Piece]:
        try:
            for kind, text, index, call_id, name in self._native:
                yield Piece(kind, text, index, call_id, name)
            if self._native.reply is not None:
                self.reply = Reply._from_json(self._native.reply)
        finally:
            if self.reply is None:
                self._native.close()

    def close(self) -> None:
        """Stops the generation."""
        self._native.close()

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _messages(messages: Messages) -> list[dict[str, Any]]:
    if isinstance(messages, str):
        return [{"role": "user", "content": messages}]
    if isinstance(messages, dict) or not isinstance(messages, (list, tuple)):
        raise TypeError("messages: a list of messages ({'role': ..., 'content': ...}), or a string for one user message")
    return list(messages)


class Model:
    """A model opened in this process.

    ``path`` is a GGUF file (the first part of a split one) or a Hugging Face model directory. ``device``: ``"auto"``
    (the first NVIDIA GPU where there is one, else the CPU), ``"cpu"``, ``"cuda"`` or ``"cuda:N"``. ``mode``:
    ``"fast"`` (8-bit activations: the default), ``"exact"`` (float32 throughout: the same
    reply on every device) or ``"fp4"`` (the fast mode, with prompts read in 4 bits on RTX 50 series GPUs).
    ``context``: the context length in tokens (default: the model's, fitted to the GPU). ``gpu_memory_gb``: the most
    GPU memory for the weights (the rest of the model runs on the CPU). ``chat_template``: a Jinja template in place
    of the model's own. ``thinking``: whether a reasoning model reasons when a request does not say (default: its
    template's choice). ``id``: the name the model goes by in replies (default: the file or directory name).
    """

    def __init__(
        self,
        path: str | PathLike[str],
        *,
        device: str = "auto",
        mode: str = "fast",
        context: int | None = None,
        gpu_memory_gb: float | None = None,
        chat_template: str | None = None,
        thinking: bool | None = None,
        id: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.id = id or self.path.name.removesuffix(".gguf")
        self._native = _native.Model(
            self.path,
            self.id,
            device=device,
            mode=mode,
            context=context,
            gpu_memory_gb=gpu_memory_gb,
            chat_template=chat_template,
            thinking=thinking,
        )
        self._tokenizer: Any = None

    @classmethod
    def pull(
        cls,
        name: str,
        *,
        progress: Callable[[str, str, int | None, int | None], None] | None = None,
        **options: Any,
    ) -> Model:
        """Opens a model by its name on the Hugging Face Hub (``org/name``, ``org/name:Q4_K_M``,
        ``org/name:path/file.gguf``, each with ``@revision`` if wanted), downloading it into the Hugging Face cache
        where it is not there already (a copy in the cache is used without asking the Hub). ``options`` are
        ``Model``'s; ``progress`` is ``pull``'s."""
        path = _native.pull(name, cached_first=True, progress=progress)
        options.setdefault("id", name)
        return cls(path, **options)

    @overload
    def chat(self, messages: Messages, *, stream: Literal[False] = False, **request: Any) -> Reply: ...

    @overload
    def chat(self, messages: Messages, *, stream: Literal[True], **request: Any) -> Stream: ...

    @overload
    def chat(self, messages: Messages, *, stream: bool, **request: Any) -> Reply | Stream: ...

    def chat(self, messages: Messages, *, stream: bool = False, **request: Any) -> Reply | Stream:
        """Generates the next message of a conversation: ``messages`` as OpenAI takes them (or a string, one user
        message), and any other field of OpenAI's chat completion request by its name. Returns the ``Reply``, or with
        ``stream=True`` a ``Stream`` of its pieces."""
        native = self._native.chat(self._request(messages, request))
        if stream:
            return Stream(native)
        return Reply._from_json(native.wait())

    def _request(self, messages: Messages, request: dict[str, Any]) -> str:
        body = dict(request)
        body.pop("stream", None)
        body["messages"] = _messages(messages)
        return json.dumps(body)

    def embed(self, input: str | list[str], **request: Any) -> list[list[float]]:
        """The embedding of each text, in order (a model that makes embeddings: an encoder, or a model that pools).
        Other fields of OpenAI's embeddings request (``dimensions``, ...) by their names."""
        # The embeddings are lists of floats: OpenAI's "float" form. Its "base64" form would be text.
        if request.get("encoding_format", "float") != "float":
            raise TypeError(f"encoding_format {request['encoding_format']!r}: embed gives lists of floats (\"float\")")
        body = dict(request)
        body["input"] = input
        body["encoding_format"] = "float"
        data = json.loads(self._native.embed(json.dumps(body)))["data"]
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]

    def rerank(self, query: str, documents: list[str], *, top_n: int | None = None) -> list[dict[str, Any]]:
        """The documents' relevance to ``query``, most relevant first, for a model made for reranking: each result
        ``{"index", "relevance_score"}``, ``index`` being the document's place in ``documents``."""
        body: dict[str, Any] = {"query": query, "documents": documents}
        if top_n is not None:
            body["top_n"] = top_n
        answer = json.loads(self._native.rerank(json.dumps(body)))
        return answer["results"] if isinstance(answer, dict) else answer

    @property
    def info(self) -> dict[str, Any]:
        """What the model is: its ``id``, ``path``, ``kind`` (``"chat"`` or ``"embedding"``), ``device``,
        ``warnings``, and what the engine reports (its context, mode and more)."""
        return json.loads(self._native.info())

    @property
    def tokenizer(self) -> Any:
        """The model's tokenizer (``tenslib.tokenizer.Tokenizer``), opened when first asked for."""
        if self._tokenizer is None:
            from tenslib.tokenizer import Tokenizer

            self._tokenizer = Tokenizer.open(self.path)
        return self._tokenizer

    def __repr__(self) -> str:
        return f"Model({str(self.path)!r}, id={self.id!r})"


def pull(
    name: str, *, progress: Callable[[str, str, int | None, int | None], None] | None = None
) -> Path:
    """Downloads a model by its name on the Hugging Face Hub into the Hugging Face cache, as ``tensrun pull`` does:
    the Hub's listing decides, so that a newer commit of the repository is fetched. Returns the path to open.
    ``progress``, when given, is called as ``progress(event, file, done, total)``, ``event`` being ``"have"``,
    ``"receiving"`` or ``"received"``. An exception it raises, or Ctrl-C, stops the download and is raised; what
    arrived stays in the cache, and the next pull resumes it."""
    return Path(_native.pull(name, cached_first=False, progress=progress))


__all__ = ["Model", "Reply", "Piece", "Stream", "pull"]
