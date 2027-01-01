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


# A tiny model for the tests of tenslib.Model: a two-block llama of width 32 with seeded random weights, a byte-level
# vocabulary (a token for each of the 256 bytes, so that any text can be written, and "<|end|>", 256, the end of a
# turn) and a chat template of its own. Its replies are nonsense, made the same way each time; the tests look at what
# the package does with them, not at what they say.
TINY_END = 256
TINY_TEMPLATE = (
    "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}assistant: {% endif %}"
)
TINY = {"embd": 32, "blocks": 2, "ff": 64, "heads": 2, "ctx": 2048, "vocab": 257}


def tiny_model_bytes(seed: int = 7, pooling: int | None = None) -> bytes:
    """The tiny model as a GGUF file (version 3): F32 tensors (type 0) aligned to 32 bytes. GGUF lists a tensor's
    sizes innermost first, so a matrix of `rows` outputs over `cols` inputs is [cols, rows]. With `pooling` (1: the mean), a
    model that makes embeddings."""
    import random

    rng = random.Random(seed)
    e, ff, v = TINY["embd"], TINY["ff"], TINY["vocab"]
    shapes = [("token_embd.weight", [e, v]), ("output_norm.weight", [e]), ("output.weight", [e, v])]
    for b in range(TINY["blocks"]):
        shapes += [
            (f"blk.{b}.attn_norm.weight", [e]),
            (f"blk.{b}.attn_q.weight", [e, e]),
            (f"blk.{b}.attn_k.weight", [e, e]),
            (f"blk.{b}.attn_v.weight", [e, e]),
            (f"blk.{b}.attn_output.weight", [e, e]),
            (f"blk.{b}.ffn_norm.weight", [e]),
            (f"blk.{b}.ffn_gate.weight", [e, ff]),
            (f"blk.{b}.ffn_up.weight", [e, ff]),
            (f"blk.{b}.ffn_down.weight", [ff, e]),
        ]

    def values(name, count):
        if name.endswith("norm.weight"):
            return [1.0] * count
        return [rng.uniform(-0.25, 0.25) for _ in range(count)]

    def key(name, kind, payload):
        return _string(name) + struct.pack("<I", kind) + payload

    tokens = [BYTE_TO_CHAR[b] for b in range(256)] + ["<|end|>"]
    kv = [
        key("general.architecture", 8, _string("llama")),
        key("llama.context_length", 4, struct.pack("<I", TINY["ctx"])),
        key("llama.embedding_length", 4, struct.pack("<I", e)),
        key("llama.block_count", 4, struct.pack("<I", TINY["blocks"])),
        key("llama.feed_forward_length", 4, struct.pack("<I", ff)),
        key("llama.attention.head_count", 4, struct.pack("<I", TINY["heads"])),
        key("llama.attention.head_count_kv", 4, struct.pack("<I", TINY["heads"])),
        key("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)),
        key("tokenizer.ggml.model", 8, _string("gpt2")),
        key("tokenizer.ggml.pre", 8, _string("qwen2")),
        key("tokenizer.ggml.tokens", 9,
            struct.pack("<IQ", 8, len(tokens)) + b"".join(_string(t) for t in tokens)),
        key("tokenizer.ggml.token_type", 9,
            struct.pack("<IQ", 5, len(tokens)) + struct.pack(f"<{len(tokens)}i", *([1] * 256 + [3]))),
        key("tokenizer.ggml.merges", 9, struct.pack("<IQ", 8, 0)),
        key("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", TINY_END)),
        key("tokenizer.ggml.add_bos_token", 7, struct.pack("<?", False)),
        key("tokenizer.chat_template", 8, _string(TINY_TEMPLATE)),
    ]
    if pooling is not None:
        kv.append(key("llama.pooling_type", 4, struct.pack("<I", pooling)))
    infos, blobs, offset = b"", [], 0
    for name, dims in shapes:
        count = 1
        for d in dims:
            count *= d
        infos += _string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", 0, offset)
        blob = struct.pack(f"<{count}f", *values(name, count))
        blob += b"\0" * (-len(blob) % 32)
        blobs.append(blob)
        offset += len(blob)
    out = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), len(kv)) + b"".join(kv) + infos
    out += b"\0" * (-len(out) % 32)
    return out + b"".join(blobs)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny") / "tiny-llama.gguf"
    path.write_bytes(tiny_model_bytes())
    return path


@pytest.fixture(scope="session")
def tiny_embedder(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny") / "tiny-embedder.gguf"
    path.write_bytes(tiny_model_bytes(pooling=1))
    return path
