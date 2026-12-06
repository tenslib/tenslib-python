"""Tokenizer files the tests write: a GGUF file with a small byte-level BPE vocabulary, and a model directory with a
tokenizer.json. Both are made here, from no model."""

import json
import struct

import pytest

# The GPT-2 byte table: a byte that prints is the character of the same number; the 68 others are U+0100, U+0101,
# ... in their order. Byte-level vocabularies spell every byte with it (a space is U+0120).
_PRINTS = [b for b in range(256) if 0x21 <= b <= 0x7E or 0xA1 <= b <= 0xAC or 0xAE <= b <= 0xFF]
BYTE_TO_CHAR = {}
_next = 0x100
for _b in range(256):
    if _b in _PRINTS:
        BYTE_TO_CHAR[_b] = chr(_b)
    else:
        BYTE_TO_CHAR[_b] = chr(_next)
        _next += 1
SPACE = BYTE_TO_CHAR[0x20]

# A GGUF vocabulary of 19 tokens: "Hello" is 11, " world" is 16, "<|end|>" is 17 (a control token, and the EOS).
GGUF_TOKENS = ["H", "e", "l", "o", SPACE, "w", "r", "d", "He", "ll", "Hell", "Hello", SPACE + "w", "or",
               SPACE + "wor", "ld", SPACE + "world", "<|end|>", "!"]
GGUF_MERGES = ["H e", "l l", "He ll", "Hell o", SPACE + " w", "o r", SPACE + "w or", "l d", SPACE + "wor ld"]


def _string(text: str) -> bytes:
    data = text.encode()
    return struct.pack("<Q", len(data)) + data


def gguf_bytes() -> bytes:
    """A GGUF file (version 3) with no tensors and the vocabulary above. GGUF's value types: 4 is a UINT32, 5 an
    INT32, 8 a string and 9 an array."""

    def key_string(key, text):
        return _string(key) + struct.pack("<I", 8) + _string(text)

    def key_strings(key, texts):
        return _string(key) + struct.pack("<IIQ", 9, 8, len(texts)) + b"".join(_string(t) for t in texts)

    types = [3 if i == 17 else 1 for i in range(len(GGUF_TOKENS))]  # 1: a normal token, 3: a control token
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, 6)
    out += key_string("tokenizer.ggml.model", "gpt2")
    out += key_string("tokenizer.ggml.pre", "qwen2")
    out += key_strings("tokenizer.ggml.tokens", GGUF_TOKENS)
    out += _string("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, len(types))
    out += struct.pack(f"<{len(types)}i", *types)
    out += key_strings("tokenizer.ggml.merges", GGUF_MERGES)
    out += _string("tokenizer.ggml.eos_token_id") + struct.pack("<II", 4, 17)
    return out


def tokenizer_json() -> dict:
    """A tokenizer.json with a byte-level BPE vocabulary: a token for each byte, four merged ones ("he", "ll",
    "hell" and " w" are 256 to 259), and the special token "<|end|>" right after them (260), as real files number
    their added tokens. (With a gap, Hugging Face's library numbers it 260 whatever the file says; this package
    keeps the file's id. A question to the format's rules.)"""
    vocab = {BYTE_TO_CHAR[b]: b for b in range(256)}
    for i, merged in enumerate(["he", "ll", "hell", SPACE + "w"]):
        vocab[merged] = 256 + i
    return {
        "version": "1.0",
        "added_tokens": [{"id": 260, "content": "<|end|>", "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": True}],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True},
        "model": {"type": "BPE", "vocab": vocab, "merges": ["h e", "l l", "he ll", SPACE + " w"]},
    }


@pytest.fixture
def gguf_file(tmp_path):
    path = tmp_path / "vocabulary.gguf"
    path.write_bytes(gguf_bytes())
    return path


@pytest.fixture
def model_dir(tmp_path):
    directory = tmp_path / "model"
    directory.mkdir()
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_json()), encoding="utf-8")
    (directory / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<|end|>"}), encoding="utf-8")
    return directory
