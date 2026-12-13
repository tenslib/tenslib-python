# Changelog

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
