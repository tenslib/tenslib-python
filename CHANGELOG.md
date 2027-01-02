# Changelog

## 0.2.4

0.2.3 was not published: this is what changed since 0.2.2.

- **Fixed:** after some emoji, no more of a reply came until it ended, and then a few letters were there twice ("it wasas for everyone"). It happened in every version, depending on the emoji
  and where in the reply it stood, and the text of a reply that isn't streamed had it too.
- **Fixed:** a reply that's stopped (`close()`, leaving the loop, Ctrl-C) now stops while the model is still reading a long text, too. It used to read all of it first, and the
  next question waited.
- `tenslib.devices()` lists the graphics cards and the processor a model can run on, with how much memory each has and how much is free.
- There are short programs to start from in [examples](https://github.com/tenslib/tenslib-python/tree/main/examples).
- Built on tenslib 0.6.7: Nemotron Cascade 3's original Hugging Face folder is read right, where it was taken for a model of 4 blocks.

## 0.2.2

- `Model.embed(texts, numpy=True)` gives the embeddings as a NumPy array of 32-bit numbers, with a row for each text. They're the same numbers as the lists', and
  arrive much faster where there are many: 2,000 of 1,024 numbers took 31 ms to turn into Python in place of 750. NumPy is only needed if you ask for this.
- Built on tenslib 0.6.6: models with 2-bit (Q2_0) weights are much faster in the fast mode, on NVIDIA cards, Macs and processors, and Nemotron models write a little
  faster on an NVIDIA card. With Q2_0 weights a reply in the fast mode can differ in its wording from 0.2.1's. The exact mode's replies are the same.

## 0.2.1

Tools with Gemma models, and those made from them:

- A tool without parameters can be called. The request failed before (`none of 2 steps follows`).
- An argument that is itself an object arrives whole. It could be cut short, so that `arguments` was not JSON.
- An optional argument can be given wherever it stands among the others.

## 0.2.0

Built on tenslib 0.6.5 (0.1.0 had tenslib 0.1.0). What that brings, in short; tenslib's own changelog has the figures:

- **Apple silicon Macs use their own graphics** (Metal). `device="metal"` asks for it, and `"auto"` takes it where it is there.
- **Pictures**: `model.chat("What's in this?", images=["cat.jpg"])`, or OpenAI's `image_url` parts with the picture inside. The model is
  opened with `projector=True` (its own: in its Hugging Face directory, or the projector file beside a GGUF file), or with that file's path.
- **Mixtures of experts larger than the graphics card are much faster**: the card keeps the experts a reply is using (`expert_store=` sets how much memory they
  get), and long prompts are read a block of the model at a time.
- **Guessing ahead** with a smaller model (`draft=`, `draft_max=`) or with the model's own block for it (`mtp=`).
- **A server**: `model.serve(port=8080)` gives other programs OpenAI's API, as `tensrun serve` does, from the model you have open. It runs until it is closed, or
  the program ends. `prompt_cache=` keeps other conversations in memory, for a server with several.
- tensrun's names for three options work too: `ctx`, `gpu_memory` and `mmproj`, for `context`, `gpu_memory_gb` and `projector`.
- New models: NemoChonk Nano, and gemma-4-12B-it from its Hugging Face directory. Many that ran before are much faster, Qwen4-35B-A3B and Nemotron 3.5 Lightning
  among them.
- In the fast mode a reply can differ from 0.1.0's in its wording. The exact mode's are the same, but for Spark X2.5's: it now follows
  its publisher's model more closely.
- Fixed: on Windows a downloaded model was stored twice, unless Developer Mode was on. Downloads of open models also failed where the computer held an expired
  Hugging Face token.

## 0.1.0



Language models, run in process (tenslib 0.1, through tensserve's engine, the path `tensrun serve` takes):

- `tenslib.Model`: a GGUF file or a Hugging Face model directory, on the CPU or an NVIDIA GPU (`device`), in the
  fast, exact or fp4 mode (`mode`), with `context`, `gpu_memory_gb`, `chat_template` and `thinking`.
- `Model.chat`: OpenAI's chat completion request by its field names; a `Reply` (`content`, `reasoning`, `tool_calls`,
  `finish_reason`, `usage`, `timings`), or with `stream=True` a `Stream` of `Piece`s. Tools and JSON schemas as the
  server takes them. Ctrl-C, leaving a stream, and `Stream.close()` from any thread stop a reply.
- `Model.embed` and `Model.rerank`, for embedding models (encoders and pooling models) and rerankers.
- `Model.pull` and `tenslib.pull`: models by their Hugging Face Hub names, downloaded into the cache huggingface_hub
  shares. Ctrl-C, or an exception from the `progress` callback, stops a download; the next one resumes it.
- `tenslib.TenslibError`, and `tenslib.RequestError` (a `ValueError`) with OpenAI's error fields; a model file that cannot be read is
  an `OSError`, and a failure inside the library a `TenslibError`.
- The tokenizers come from tenslib now (its re-exported tenstok), so that the package holds one copy of them.

## 0.0.1

The first public release: an early one, with the tokenizers.

- `tenslib.tokenizer.Tokenizer`: a language model's tokenizer from a GGUF file or a Hugging Face directory (tenstok
  0.3): `open`, `encode`, `decode`, `decode_bytes`, `piece`, `token_id`, `token_text`, the special tokens and the
  tokens that end a reply, `warnings`.
- `StreamDecoder`: the text of a reply as its tokens arrive.
- `TokenizerError`; a file that cannot be read is an `OSError`.
