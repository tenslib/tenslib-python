# tenslib

Running language models, from Python. This early release has the tokenizers: text to a model's token ids and back,
read from the model's own files, giving the ids the model was trained with.

```bash
pip install tenslib
```

```python
from tenslib.tokenizer import Tokenizer

tok = Tokenizer.open("model.gguf")      # a GGUF file, a Hugging Face model directory, or its tokenizer.json
ids = tok.encode("Hello, world!")       # the model's special tokens added (a BOS, if it adds one)
print(len(ids), tok.decode(ids, remove_special=True))

# A reply generated a token at a time: each piece of text once it is final.
stream = tok.stream()
for i in ids:
    print(stream.push(i), end="")
print(stream.finish())
```

- **From a GGUF file:** the vocabulary in the file's metadata, tokenized as llama.cpp tokenizes it (byte-level BPE
  with each of its pre-tokenizers, SentencePiece-style, Unigram, WordPiece), without loading the model's weights.
- **From a Hugging Face directory:** `tokenizer.json` as Hugging Face's tokenizers library runs it, with what
  `tokenizer_config.json` and the files beside it change (the BOS and EOS tokens, the end of a reply).
- **A user's text stays text:** `encode(text, parse_special=False)`, the default, reads `<|im_end|>` in the text as
  ordinary characters; `parse_special=True` reads it as the control token, for text a chat template wrote.
- **Fast:** the work is done in Rust ([tenstok](https://github.com/tenslib/tenstok)), with Python's lock let go of,
  so threads can tokenize side by side.

| `Tokenizer` | |
|---|---|
| `Tokenizer.open(path)` | a GGUF file, a model directory, or a `tokenizer.json` |
| `encode(text, *, add_special=True, parse_special=False)` | the token ids, a `list[int]` |
| `decode(ids, *, remove_special=False, unparse_special=False)` | the text (`decode_bytes` for the bytes) |
| `piece(id)`, `token_text(id)`, `token_id(text)` | one token's bytes, its stored text, a text's id |
| `bos`, `eos`, `end_of_generation`, `len(tok)` | the special tokens, the tokens that end a reply, the vocabulary's size |
| `warnings` | what the files hold that a user should know (a default taken, a part read another way) |
| `stream()` | a `StreamDecoder`: `push(id)` gives the text that is final, `finish()` the rest |

Errors: a file that cannot be read is an `OSError` (a missing one `FileNotFoundError`); a tokenizer that cannot be
used, or a text that cannot be tokenized, is a `tenslib.tokenizer.TokenizerError`, a `ValueError`.

Wheels for CPython 3.10 and later on Linux (x86-64, AArch64), macOS and Windows; no other Python package is needed.

## What it does not do

It encodes one text at a time (no pairs, padding or truncation), and does not train tokenizers. In a
`tokenizer.json` only the BPE model is read; a WordPiece or Unigram vocabulary is read from a GGUF file. What is not
covered is refused when the tokenizer is opened, with a message that names it.

## The rest of tenslib

tenslib's libraries are written in Rust ([the tenslib organisation](https://github.com/tenslib)); this package gives
Python their tokenizers. More follows under the names the Rust crate `tenslib` gives them: grammars that hold a
model's output to a form, chat templates, and running the models.

## Checks

`make check`: formatting, the ASCII rule, clippy, and the package built into `.venv` with its tests, which build the
tokenizer files they read and compare with Hugging Face's tokenizers library where that reads the same file.

## Licence

Copyright (c) 2026 goldnode and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The wheels hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
