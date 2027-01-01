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

It uses your NVIDIA graphics card if you have one, or the graphics in an Apple silicon Mac, and your processor if not. For NVIDIA you only need the normal
driver, not the CUDA toolkit.

If you've used OpenAI's API you'll recognise it, as requests and replies look the same.

- **Models** come from a GGUF file, a Hugging Face model folder, or straight from Hugging Face by name.
- **Chat** takes the same settings as OpenAI's (`messages`, `max_tokens`, `temperature`, `seed`, `stop`, `tools`, `tool_choice`, `response_format` and so on).
  A reply has `content`, `reasoning`, `tool_calls`, `finish_reason` and `usage`.
- **Replies as they're written:** `stream=True` gives you pieces (`"answer"`, `"reasoning"` or `"tool_call"`). Leave the loop, or press Ctrl-C, to stop
  the model.
- **Tools and JSON answers** work with any chat model. With a JSON schema, the model can only write JSON that fits.
- **Pictures,** with a model that can see: `model.chat("What's in this?", images=["cat.jpg"])`, as PNG or JPEG. Open it with
  `projector=True` to load the part that sees: it's in a Hugging Face folder, or in the `mmproj` file beside a GGUF. You can give that file's path instead.
- **A server for other programs:** `with model.serve(port=8080) as server:` gives them OpenAI's API at `server.url + "/v1"`, and a page to chat on if you open
  `server.url` in a browser. `model.serve().wait()` keeps going until you press Ctrl-C. Only your own computer can reach it unless you say otherwise.
- **Embeddings and reranking,** with models made for them: `model.embed(["text", ...])` and `model.rerank(query, documents)`.
  With `numpy=True`, `embed` gives you a NumPy array, which is much quicker to search when there are many.
- **Downloads** go in the same place as Hugging Face's own tools use, so nothing gets downloaded twice. They carry on if they're cut off, and every file is
  checked. A model you already have opens without going online.
- **Fast or exact:** fast is the default. `mode="exact"` gives the same reply on every computer, only slower. `"fp4"` reads prompts in 4 bits, on an RTX 50 series card.
  `device="cpu"` leaves the graphics card alone.
- **Models bigger than your graphics card** run partly on your processor. With an MoE model, the card keeps the experts it's using.
- **Guessing ahead** makes replies faster when they repeat what's in the chat, and needs no setting up. You can also give it a smaller model to guess with
  (`draft=`), or use a model's own guesser if its file has one (`mtp=True`). Those two are for NVIDIA cards: on the Mac I tried, a second model
  made it slower.
- **Other Python threads keep running** while a model works. Each model does one request at a time, and others wait their turn.

There are short programs to start from in [examples](https://github.com/tenslib/tenslib-python/tree/main/examples).

## What's in it

| `tenslib.Model(path, ...)` | |
|---|---|
| `device`, `mode`, `context`, `gpu_memory_gb` | where and how it runs (`"auto"`, `"cpu"`, `"cuda:N"`, `"metal"`; `"fast"`, `"exact"`, `"fp4"`) |
| `projector` | the part that lets it see pictures: `True` for its own, or a file |
| `draft`, `draft_max`, `mtp`, `expert_store` | a model to guess ahead with, and how many tokens at a time; the model's own guesser; the card's memory for an MoE model's experts (`"auto"`, `"off"` or GiB) |
| `prompt_cache` | GiB of memory for remembering other conversations, if you switch between several (0 unless you set it) |
| `chat_template`, `thinking`, `id` | a template in place of the model's; whether it reasons unasked; its name in replies |
| `chat(messages, *, images=(), stream=False, **request)` | a `Reply`, or a `Stream` of `Piece`s whose `reply` is set at its end |
| `serve(host="127.0.0.1", port=8080, *, api_key=None, chat_page=True)` | a running `Server`, with `url`, `wait()` and `close()` |
| `embed(input, numpy=False, **request)`, `rerank(query, documents)` | vectors, as lists or a NumPy array; documents' scores, most relevant first |
| `info`, `tokenizer` | what the model is (device, context, warnings); its `Tokenizer` |
| `tenslib.devices()` | your graphics cards and processor, with the `id` that `device` takes, and their `name`, `memory` and `free` memory in bytes |
| `Model.pull(name, ...)`, `tenslib.pull(name)` | open by Hub name (the cache first); download (the Hub's latest) |

If you know [tensrun](https://github.com/goldnode/tensrun), most options have the names you're used to:

| tensrun | here |
|---|---|
| `--device`, `--mode`, `--draft`, `--draft-max`, `--mtp`, `--expert-store`, `--chat-template` | the same, with `_` for `-` (`chat_template` takes the template's text, not a file) |
| `--ctx`, `--gpu-memory`, `--mmproj` | `context`, `gpu_memory_gb`, `projector`, or tensrun's own names |
| `--temp`, `--top-p`, `--seed`, `--max-tokens` and so on | `temperature`, `top_p`, `seed`, `max_tokens`, given to `chat()` |
| `tensrun serve --host --port --api-key` | `model.serve(host, port, api_key=...)`, for that one model |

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

It can't work on several requests at the same time, listen to sound or watch video, or give you log probabilities. The tokenizer does one text at a time (no pairs, padding or truncation), and can't be trained. If you ask for
something it can't do, it tells you.

## The rest of the project

This is built on [tenslib](https://github.com/tenslib/tenslib), a Rust library, and a spare time project I started to learn how language models work. There's also
[tenslib for Node](https://github.com/tenslib/tenslib-node), and [tensrun](https://github.com/goldnode/tensrun) if you'd like a chat program, or a server with the same API.

## Working on it

`make check` runs everything: formatting, clippy, building the package into `.venv`, and the tests. The tests make their own files, including a tiny model with
random weights. It talks nonsense, but it shows that everything round it works. The tokenizers are compared with Hugging Face's own library.

## Licence

Copyright (c) 2026-2027 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The wheels hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
