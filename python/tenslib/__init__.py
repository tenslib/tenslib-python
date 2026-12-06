"""tenslib: running language models, from Python.

The Python package of the tenslib libraries (https://github.com/tenslib), written in Rust. This early release has
the tokenizers: ``tenslib.tokenizer`` turns text into a model's token ids and back, reading the tokenizer from the
model's own files (a GGUF file, or a Hugging Face directory's ``tokenizer.json``). More of tenslib follows, under the
names its Rust crate gives it.
"""

from importlib.metadata import PackageNotFoundError, version

from tenslib import tokenizer

try:
    __version__ = version("tenslib")
except PackageNotFoundError:  # run from a source tree that was never installed
    __version__ = "0+unknown"

__all__ = ["tokenizer", "__version__"]
