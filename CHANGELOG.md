# Changelog

## 0.0.1

The first public release: an early one, with the tokenizers.

- `tenslib.tokenizer.Tokenizer`: a language model's tokenizer from a GGUF file or a Hugging Face directory (tenstok
  0.3): `open`, `encode`, `decode`, `decode_bytes`, `piece`, `token_id`, `token_text`, the special tokens and the
  tokens that end a reply, `warnings`.
- `StreamDecoder`: the text of a reply as its tokens arrive.
- `TokenizerError`; a file that cannot be read is an `OSError`.
