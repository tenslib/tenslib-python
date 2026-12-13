"""A language model's tokenizer: text to token ids and back.

>>> from tenslib.tokenizer import Tokenizer
>>> tok = Tokenizer.open("model.gguf")          # or a Hugging Face directory, or its tokenizer.json
>>> ids = tok.encode("Hello, world!")
>>> tok.decode(ids)
'Hello, world!'

From a GGUF file the ids are the ones the file's vocabulary and tokenizer type give; from a ``tokenizer.json`` they are
the ones Hugging Face's tokenizers library gives, with what the files beside it (``tokenizer_config.json``) change.
The work is done in Rust (the crate tenstok), with Python's lock let go of meanwhile.

- ``Tokenizer``: ``open``, ``encode``, ``decode``, ``decode_bytes``, ``piece``, ``token_id``, ``token_text``,
  ``bos``, ``eos``, ``end_of_generation``, ``warnings``, ``len()``.
- ``StreamDecoder`` (``Tokenizer.stream()``): the text of a reply as its tokens arrive.
- ``TokenizerError`` (a ``ValueError``): files that cannot be used, text that cannot be tokenized. A file that cannot
  be read is an ``OSError``, a missing one ``FileNotFoundError``.
"""

from tenslib._native import StreamDecoder, Tokenizer, TokenizerError

__all__ = ["Tokenizer", "StreamDecoder", "TokenizerError"]
