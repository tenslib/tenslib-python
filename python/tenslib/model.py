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

import base64
import ipaddress
import json
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

from tenslib import _native
from tenslib.errors import RequestError, TenslibError

if TYPE_CHECKING:  # it is not needed to run: only who asks for arrays has it
    from numpy import float32
    from numpy.typing import NDArray

_native.set_errors(TenslibError, RequestError)

Messages = str | list[dict[str, Any]]
Images = Sequence["str | PathLike[str] | bytes"]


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


def _either(name: str, value: Any, other: str, same: Any) -> Any:
    """The option given as ``name`` or by its other name, not both."""
    if value is not None and same is not None:
        raise TypeError(f"{name} and {other} are the same option: give one of them")
    return same if value is None else value


def _this_computer(host: str) -> bool:
    """Whether ``host`` is an address only this computer can reach."""
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Server:
    """A model being served over HTTP (``Model.serve``): ``url`` is its address, to which OpenAI's clients add ``/v1``.

    It answers until ``close()``, the end of a ``with`` block, or the end of the program."""

    def __init__(self, native: Any) -> None:
        self._native = native
        # An address of all of them is not one to connect to: this computer's own is.
        self.url: str = native.address.replace("//0.0.0.0:", "//127.0.0.1:").replace("//[::]:", "//[::1]:")

    @property
    def running(self) -> bool:
        """Whether it still answers."""
        return self._native.running

    def wait(self) -> None:
        """Waits until the server is closed (from another thread). Ctrl-C closes it, and is raised."""
        self._native.wait()

    def close(self) -> None:
        """Stops the server. A reply under way ends where it is."""
        self._native.close()

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Server({self.url!r}{'' if self.running else ', closed'})"


def _own_projector(path: Path) -> Path:
    """The projector of the model at ``path``: the directory itself, or the projector file beside a GGUF file (of several, the
    one in F16 or BF16, as they are published in more than one format)."""
    if path.is_dir():
        return path
    beside = sorted(f for f in path.parent.glob("*.gguf") if "mmproj" in f.name.lower())
    for form in ("bf16", "f16", ""):
        for file in beside:
            if form in file.name.lower():
                return file
    raise FileNotFoundError(
        f"projector=True: no projector file (mmproj-....gguf) beside {path}. It is published with the model: "
        "download it with tenslib.pull(\"org/name:mmproj-....gguf\") and give its path"
    )


def _with_images(messages: list[dict[str, Any]], images: Images) -> list[dict[str, Any]]:
    """``messages`` with ``images`` in the last user message, as OpenAI's ``image_url`` parts, before what it says."""
    if isinstance(images, (str, bytes, PathLike)):
        images = [images]
    parts: list[dict[str, Any]] = []
    for image in images:
        data = image if isinstance(image, bytes) else Path(image).read_bytes()
        kind = "png" if data.startswith(b"\x89PNG") else "jpeg"
        url = f"data:image/{kind};base64,{base64.b64encode(data).decode()}"
        parts.append({"type": "image_url", "image_url": {"url": url}})
    if not parts:
        return messages
    at = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), None)
    if at is None:
        raise ValueError("images: there is no user message to show them with")
    said = messages[at].get("content") or []
    said = [{"type": "text", "text": said}] if isinstance(said, str) else list(said)
    return [*messages[:at], {**messages[at], "content": parts + said}, *messages[at + 1 :]]


class Model:
    """A model opened in this process.

    ``path`` is a GGUF file (the first part of a split one) or a Hugging Face model directory. ``device``: ``"auto"``
    (the first NVIDIA GPU, or an Apple silicon Mac's own, where there is one, else the CPU), ``"cpu"``, ``"cuda"``,
    ``"cuda:N"`` or ``"metal"``. ``mode``:
    ``"fast"`` (8-bit activations: the default), ``"exact"`` (float32 throughout: the same
    reply on every device) or ``"fp4"`` (the fast mode, with prompts read in 4 bits on RTX 50 series GPUs).
    ``context``: the context length in tokens (default: the model's, fitted to the GPU). ``gpu_memory_gb``: the most
    GPU memory for the weights (the rest of the model runs on the CPU). ``chat_template``: a Jinja template in place
    of the model's own. ``thinking``: whether a reasoning model reasons when a request does not say (default: its
    template's choice). ``id``: the name the model goes by in replies (default: the file or directory name).

    ``projector``: with it, a model that can sees pictures: its projector file (``mmproj-....gguf``), or ``True`` for the
    model's own (the one beside a GGUF file; a Hugging Face directory holds its own). ``draft``: a smaller model of the same family that guesses ahead for this one, up to
    ``draft_max`` tokens at a time; ``mtp``: the model's own block for that, where its file has one (``True``, or how many
    tokens at a time). ``expert_store``: for a mixture of experts larger than the GPU, the GPU memory for the experts in
    use: ``"auto"``, ``"off"`` or GiB. ``prompt_cache``: GiB of the computer's memory that remember other conversations, for a
    model that goes back and forth between several (``serve``, say), so that they are not read again from their start.

    ``ctx``, ``gpu_memory`` and ``mmproj`` are tensrun's names for ``context``, ``gpu_memory_gb`` and ``projector``, and mean
    the same.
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
        projector: str | PathLike[str] | bool | None = None,
        draft: str | PathLike[str] | None = None,
        draft_max: int = 3,
        mtp: bool | int = False,
        expert_store: str | float = "auto",
        prompt_cache: float = 0.0,
        ctx: int | None = None,
        gpu_memory: float | None = None,
        mmproj: str | PathLike[str] | bool | None = None,
    ) -> None:
        context = _either("context", context, "ctx", ctx)
        gpu_memory_gb = _either("gpu_memory_gb", gpu_memory_gb, "gpu_memory", gpu_memory)
        projector = _either("projector", projector, "mmproj", mmproj)
        if isinstance(expert_store, str) and expert_store not in ("auto", "off"):
            raise ValueError(f"expert_store {expert_store!r}: \"auto\", \"off\" or an amount of memory in GiB")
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
            projector=_own_projector(self.path) if projector is True else projector or None,
            draft=draft,
            draft_max=draft_max,
            mtp=(3 if mtp is True else mtp) or None,
            expert_store={"auto": None, "off": 0.0}[expert_store] if isinstance(expert_store, str) else expert_store,
            prompt_cache=prompt_cache,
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
    def chat(
        self, messages: Messages, *, images: Images = ..., stream: Literal[False] = False, **request: Any
    ) -> Reply: ...

    @overload
    def chat(self, messages: Messages, *, images: Images = ..., stream: Literal[True], **request: Any) -> Stream: ...

    @overload
    def chat(self, messages: Messages, *, images: Images = ..., stream: bool, **request: Any) -> Reply | Stream: ...

    def chat(
        self, messages: Messages, *, images: Images = (), stream: bool = False, **request: Any
    ) -> Reply | Stream:
        """Generates the next message of a conversation: ``messages`` as OpenAI takes them (or a string, one user
        message), and any other field of OpenAI's chat completion request by its name. ``images``: PNG or JPEG files (paths,
        or their bytes) shown with the last user message, before its text. Returns the ``Reply``, or with ``stream=True`` a
        ``Stream`` of its pieces."""
        native = self._native.chat(self._request(_with_images(_messages(messages), images), request))
        if stream:
            return Stream(native)
        return Reply._from_json(native.wait())

    def _request(self, messages: list[dict[str, Any]], request: dict[str, Any]) -> str:
        body = dict(request)
        body.pop("stream", None)
        body["messages"] = messages
        return json.dumps(body)

    def serve(
        self, host: str = "127.0.0.1", port: int = 8080, *, api_key: str | None = None, chat_page: bool = True
    ) -> Server:
        """Serves the model over HTTP with OpenAI's API, as ``tensrun serve`` does, and returns the running ``Server`` at
        once: the work is on threads of its own. ``port`` 0 takes a free one. ``api_key``: a key every request must carry
        (``Authorization: Bearer ...``). ``chat_page``: whether a browser that opens ``Server.url`` gets a page to chat on.

        >>> with model.serve(port=8080) as server:
        ...     client = openai.OpenAI(base_url=server.url + "/v1", api_key="none")

        ``model.serve().wait()`` serves until Ctrl-C. By default only this computer can reach it; another ``host``
        (``"0.0.0.0"``: every address) opens it to others, and should have a key. The model can still be used from Python
        meanwhile: requests from both take turns."""
        if api_key == "":
            raise ValueError("api_key: an empty key (None asks for none)")
        if api_key is None and not _this_computer(host):
            warnings.warn(
                f"serving on {host} without an api_key: any computer that can reach this one can use the model", stacklevel=2
            )
        address = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
        return Server(self._native.serve(address, api_key=api_key, chat_page=chat_page))

    @overload
    def embed(self, input: str | list[str], *, numpy: Literal[False] = False, **request: Any) -> list[list[float]]: ...

    @overload
    def embed(self, input: str | list[str], *, numpy: Literal[True], **request: Any) -> NDArray[float32]: ...

    def embed(self, input: str | list[str], *, numpy: bool = False, **request: Any) -> list[list[float]] | NDArray[float32]:
        """The embedding of each text, in order (a model that makes embeddings: an encoder, or a model that pools).
        With ``numpy=True``, as a NumPy array of 32-bit numbers with a row for each, which takes far less memory and time
        where there are many (NumPy must be installed). Other fields of OpenAI's embeddings request (``dimensions``, ...)
        by their names."""
        # Lists of floats are OpenAI's "float" form. Its "base64" form is the same numbers' bytes as text: an array's.
        if request.get("encoding_format", "float") != "float":
            raise TypeError(f"encoding_format {request['encoding_format']!r}: embed gives lists of floats (\"float\"), or an array with numpy=True")
        if numpy:
            try:
                import numpy as np
            except ImportError:
                raise ImportError("numpy=True needs NumPy: pip install numpy") from None
        body = dict(request)
        body["input"] = input
        body["encoding_format"] = "base64" if numpy else "float"
        data = json.loads(self._native.embed(json.dumps(body)))["data"]
        data.sort(key=lambda item: item["index"])
        if numpy:
            # (From a bytearray, so that the array may be written to.)
            values = bytearray().join(base64.b64decode(item["embedding"]) for item in data)
            return np.frombuffer(values, dtype="<f4").reshape(len(data), -1)
        return [item["embedding"] for item in data]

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


__all__ = ["Model", "Reply", "Piece", "Server", "Stream", "pull"]
