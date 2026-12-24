# tenslib

Run language models inside your own Python program. There's no server to set up: open a model file and talk to it.

```bash
pip install tenslib
```

```python
import tenslib

model = tenslib.Model("Qwen3-0.6B-Q8_0.gguf")                  # a GGUF file or a Hugging Face model directory
model = tenslib.Model.pull("Qwen/Qwen3-0.6B-GGUF:Q8_0")        # or by its name on the Hugging Face Hub

reply = model.chat([{"role": "user", "content": "Why is the sky blue?"}], max_tokens=300)
print(reply.content)

for piece in model.chat("Tell me a short story", stream=True):    # a string is one user message
    print(piece.text, end="", flush=True)
```

It uses your NVIDIA graphics card if you have one, and your processor if not. You only need NVIDIA's normal driver, not the CUDA toolkit.

If you've used OpenAI's API you'll recognise it, as requests and replies look the same.

- **Models** come from a GGUF file, a Hugging Face model folder, or straight from Hugging Face by name.
- **Chat** takes the same settings as OpenAI's (`messages`, `max_tokens`, `temperature`, `seed`, `stop`, `tools`, `tool_choice`, `response_format` and so on).
  A reply has `content`, `reasoning`, `tool_calls`, `finish_reason` and `usage`.
- **Replies as they're written:** `stream=True` gives you pieces (`"answer"`, `"reasoning"` or `"tool_call"`). Leave the loop, or press Ctrl-C, to stop
  the model.
- **Tools and JSON answers** work with any chat model. With a JSON schema, the model can only write JSON that fits.
- **Embeddings and reranking,** with models made for them: `model.embed(["text", ...])` and `model.rerank(query, documents)`.
- **Downloads** go in the same place as Hugging Face's own tools use, so nothing gets downloaded twice. They carry on if they're cut off, and every file is
  checked. A model you already have opens without going online.
- **Fast or exact:** fast is the default. `mode="exact"` gives the same reply on every computer, only slower. `"fp4"` reads prompts in 4 bits, on an RTX 50 series card.
  `device="cpu"` leaves the graphics card alone.
- **Other Python threads keep running** while a model works. Each model does one request at a time, and others wait their turn.

## What's in it

| `tenslib.Model(path, ...)` | |
|---|---|
| `device`, `mode`, `context`, `gpu_memory_gb` | where and how it runs (`"auto"`, `"cpu"`, `"cuda:N"`; `"fast"`, `"exact"`, `"fp4"`) |
| `chat_template`, `thinking`, `id` | a template in place of the model's; whether it reasons unasked; its name in replies |
| `chat(messages, *, stream=False, **request)` | a `Reply`, or a `Stream` of `Piece`s whose `reply` is set at its end |
| `embed(input, **request)`, `rerank(query, documents)` | vectors; documents' scores, most relevant first |
| `info`, `tokenizer` | what the model is (device, context, warnings); its `Tokenizer` |
| `Model.pull(name, ...)`, `tenslib.pull(name)` | open by Hub name (the cache first); download (the Hub's latest) |

If something goes wrong you get:

- `tenslib.RequestError` (a `ValueError`) if the model can't do what you asked, with OpenAI's `status`, `type`, `param` and `code`
- `tenslib.TenslibError` if the model can't be opened or run
- an `OSError` if the file can't be read (`FileNotFoundError` if it isn't there)

It works with Python 3.10 and later on Linux (x86-64 and ARM), macOS (Apple silicon and Intel) and Windows, and doesn't need any other Python package.

## Just the tokenizer

If you only want to turn text into tokens, or count them, you don't need to load the model:

```python
from tenslib.tokenizer import Tokenizer

tok = Tokenizer.open("model.gguf")      # a GGUF file, a Hugging Face model directory, or its tokenizer.json
ids = tok.encode("Hello, world!")       # the model's special tokens added (a BOS, if it adds one)
print(len(ids), tok.decode(ids, remove_special=True))
```

- It opens a GGUF file, a Hugging Face model folder, or a `tokenizer.json`. The tokens are the ones the model was trained with, and the settings in the
  files beside a `tokenizer.json` are used too.
- `<|im_end|>` in your text is treated as ordinary characters, so people can't slip control tokens in. For text that a chat template wrote, use
  `parse_special=True`.
- There's also `decode_bytes`, `piece`, `token_text`, `token_id`, `bos`, `eos`, `end_of_generation`, `len(tok)`, `warnings`, and `stream()` for reading a
  reply as its tokens arrive.
- If a tokenizer can't be used you get a `TokenizerError`.

## What it doesn't do yet

It can't look at pictures (models that can will still work with text), work on several requests at the same time, or give you log probabilities. The tokenizer does one text at a time (no pairs, padding or truncation), and can't be trained. If you ask for
something it can't do, it tells you.

## The rest of the project

This is built on [tenslib](https://github.com/tenslib/tenslib), a Rust library, and a spare time project I started to learn how language models work. There's also
[tenslib for Node](https://github.com/tenslib/tenslib-node), and [tensrun](https://github.com/goldnode/tensrun) if you'd like a chat program, or a server with the same API.

## Working on it

`make check` runs everything: formatting, clippy, building the package into `.venv`, and the tests. The tests make their own files, including a tiny model with
random weights. It talks nonsense, but it shows that everything round it works. The tokenizers are compared with Hugging Face's own library.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The wheels hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
