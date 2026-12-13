# tenslib

Language models, run in your own Python process: chat with streaming, tool calls and structured output, embeddings
and reranking, from GGUF files and Hugging Face model directories, on the CPU or an NVIDIA GPU. Requests and replies
take the shape of OpenAI's API, so what you know from it carries over, with no server in between.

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

- **OpenAI's request, in process:** `chat` takes the fields of OpenAI's chat completions by their names (`messages`,
  `max_tokens`, `temperature`, `seed`, `stop`, `tools`, `tool_choice`, `response_format`, ...); a `Reply` has
  `content`, `reasoning`, `tool_calls` (OpenAI's form), `finish_reason` and `usage`.
- **Tools and structured output:** a model calls your tools in the format its own chat template defines, and a JSON
  schema (`response_format`) holds a reply to its form, by a grammar, whatever the model.
- **Streaming:** `stream=True` gives `Piece`s as they are generated (`"answer"`, `"reasoning"`, `"tool_call"`);
  leaving the loop stops the generation, and Ctrl-C stops a reply.
- **Embeddings and reranking:** `model.embed(["text", ...])` for embedding models (BERT-style encoders, Qwen3
  Embedding and other pooling models), `model.rerank(query, documents)` for rerankers.
- **The Hugging Face Hub:** `Model.pull("org/name:Q4_K_M")` downloads into the Hugging Face cache, shared with
  huggingface_hub (resumed, each file checked), and opens a copy already there without the network.
- **GPUs without setup:** an NVIDIA GPU is used where there is one; it needs only NVIDIA's driver, no CUDA toolkit.
  `device="cpu"` keeps to the CPU.
- **Exact or fast:** `mode="exact"` computes in float32 throughout, the same reply on every machine; `"fast"`, the
  default, rounds activations to 8 bits for speed; `"fp4"` reads prompts in 4 bits on RTX 50 series GPUs.
- **Threads:** Python's lock is let go of while a model works; one request runs at a time on a model, and others
  wait their turn.

| `tenslib.Model(path, ...)` | |
|---|---|
| `device`, `mode`, `context`, `gpu_memory_gb` | where and how it runs (`"auto"`, `"cpu"`, `"cuda:N"`; `"fast"`, `"exact"`, `"fp4"`) |
| `chat_template`, `thinking`, `id` | a template in place of the model's; whether it reasons unasked; its name in replies |
| `chat(messages, *, stream=False, **request)` | a `Reply`, or a `Stream` of `Piece`s whose `reply` is set at its end |
| `embed(input, **request)`, `rerank(query, documents)` | vectors; documents' scores, most relevant first |
| `info`, `tokenizer` | what the model is (device, context, warnings); its `Tokenizer` |
| `Model.pull(name, ...)`, `tenslib.pull(name)` | open by Hub name (the cache first); download (the Hub's latest) |

Errors: `tenslib.RequestError` (a `ValueError`) for a request the model refuses, with OpenAI's `status`, `type`,
`param` and `code`; `tenslib.TenslibError` for a model that cannot be opened or run; a file that cannot be read is an
`OSError` (a missing one `FileNotFoundError`).

### The tokenizers on their own

```python
from tenslib.tokenizer import Tokenizer

tok = Tokenizer.open("model.gguf")      # a GGUF file, a Hugging Face model directory, or its tokenizer.json
ids = tok.encode("Hello, world!")       # the model's special tokens added (a BOS, if it adds one)
print(len(ids), tok.decode(ids, remove_special=True))
```

- **From a GGUF file:** the vocabulary in the file's metadata, tokenized as the GGUF format's tokenizer types define
  (byte-level BPE with each of its pre-tokenizers, SentencePiece-style, Unigram, WordPiece), without loading the model's weights.
- **From a Hugging Face directory:** `tokenizer.json` as Hugging Face's tokenizers library runs it, with what
  `tokenizer_config.json` and the files beside it change (the BOS and EOS tokens, the end of a reply).
- **A user's text stays text:** `encode(text, parse_special=False)`, the default, reads `<|im_end|>` in the text as
  ordinary characters; `parse_special=True` reads it as the control token, for text a chat template wrote.
- `decode_bytes`, `piece`, `token_text`, `token_id`, `bos`, `eos`, `end_of_generation`, `len(tok)`, `warnings`, and
  `stream()` for the text of a reply as its tokens arrive. A tokenizer that cannot be used is a `TokenizerError`.

Wheels for CPython 3.10 and later on Linux (x86-64, AArch64), macOS (Apple silicon and Intel) and Windows; no other
Python package is needed.

## What it does not do

Pictures (models that read images run without them here), several requests computed together, and log
probabilities are not in this release. The tokenizers encode one text at a time (no pairs, padding or truncation)
and do not train. What is not covered is refused with a message that names it.

## The rest of tenslib

tenslib's libraries are written in Rust ([the tenslib organisation](https://github.com/tenslib)); this package gives
Python their models and tokenizers. A server with the same API is `tensrun serve`
([tensrun](https://github.com/goldnode/tensrun)), and Node has [tenslib for Node](https://github.com/tenslib/tenslib-node).

## Checks

`make check`: formatting, the ASCII rule, clippy, and the package built into `.venv` with its tests. The tests write
the files they read: tokenizer files, compared with Hugging Face's tokenizers library where that reads the same file,
and a tiny model with random weights, whose replies say nothing but show what the package does with them (streams,
tool calls, JSON schemas, errors, the Hugging Face cache).

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode) and contributors.

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option. The wheels hold compiled Rust crates under their own licences: THIRD-PARTY-LICENSES.txt.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 licence, shall be dual licensed as above, without any additional terms or conditions.
