"""tenslib: language models, run in your own process, from Python.

The Python package of the tenslib libraries (https://github.com/tenslib), written in Rust.

>>> import tenslib
>>> model = tenslib.Model("model.gguf")                      # a GGUF file or a Hugging Face model directory
>>> print(model.chat("Why is the sky blue?", max_tokens=200).content)

- ``tenslib.Model``: chat (streaming, tools, structured output) as OpenAI's API takes it, embeddings, reranking;
  ``Model.pull`` opens a model by its name on the Hugging Face Hub, and ``Model.serve`` serves one to other programs.
- ``tenslib.devices``: what a model can run on here, and how much memory each has.
- ``tenslib.pull``: a download from the Hugging Face Hub into its cache.
- ``tenslib.tokenizer``: a model's tokenizer on its own, text to token ids and back.
- ``tenslib.errors``: ``TenslibError`` and ``RequestError``.
"""

from importlib.metadata import PackageNotFoundError, version

from tenslib import tokenizer
from tenslib._devices import Device, devices
from tenslib.errors import RequestError, TenslibError
from tenslib.model import Model, Piece, Reply, Server, Stream, pull

try:
    __version__ = version("tenslib")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = [
    "Model", "Reply", "Piece", "Server", "Stream", "pull", "Device", "devices", "TenslibError", "RequestError", "tokenizer", "__version__",
]
