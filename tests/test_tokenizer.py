"""tenslib.tokenizer on the files conftest.py writes: what each call gives, and the errors."""

import json

import pytest

import tenslib
from tenslib.tokenizer import StreamDecoder, Tokenizer, TokenizerError


def test_a_gguf_files_tokenizer_encodes_and_decodes(gguf_file):
    tok = Tokenizer.open(gguf_file)
    assert (tok.kind, len(tok)) == ("gguf", 19)
    ids = tok.encode("Hello world!")
    assert ids == [11, 16, 18]
    assert tok.decode(ids) == "Hello world!"
    # A "gpt2" vocabulary's BOS id is 11 unless a key says otherwise, as in llama.cpp (here id 11 happens to be
    # "Hello"); it adds no BOS, so none is in the ids above.
    assert (tok.eos, tok.bos, tok.end_of_generation) == (17, 11, [17])
    assert tok.token_id("Hello") == 11 and tok.token_text(16) == "\u0120world" and tok.token_text(999) is None
    assert tok.piece(16) == b" world"
    # Text that spells a control token is that token only when the caller says the text may hold them.
    assert tok.encode("<|end|>", add_special=False, parse_special=True) == [17]
    assert tok.encode("<|end|>", add_special=False) != [17]
    # A control token is left out of the text unless asked for.
    assert tok.decode([11, 17]) == "Hello"
    assert tok.decode([11, 17], unparse_special=True) == "Hello<|end|>"
    assert "gguf" in repr(tok) and "19 tokens" in repr(tok)


def test_a_directorys_tokenizer_encodes_and_decodes(model_dir):
    for path in [model_dir, model_dir / "tokenizer.json", str(model_dir)]:
        tok = Tokenizer.open(path)
        assert tok.kind == "huggingface" and tok.warnings == []
        ids = tok.encode("hello w<|end|>", add_special=False, parse_special=True)
        assert ids == [258, ord("o"), 259, 260]
        assert tok.decode(ids, unparse_special=True) == "hello w<|end|>"
        # The file beside tokenizer.json names the token that ends a reply.
        assert tok.eos == 260 and tok.token_text(260) == "<|end|>"


def test_a_reply_is_decoded_as_its_tokens_arrive(model_dir):
    tok = Tokenizer.open(model_dir)
    ids = tok.encode("h\u00e9llo", add_special=False)
    assert len(ids) == 5  # the two bytes of U+00E9 are two tokens
    stream = tok.stream()
    assert isinstance(stream, StreamDecoder)
    pieces = [stream.push(i) for i in ids] + [stream.finish()]
    assert pieces == ["h", "", "\u00e9", "ll", "o", ""]
    # As bytes, the first of the two ends inside the character.
    assert tok.decode_bytes(ids[:2], remove_special=True) == b"h\xc3"
    assert tok.decode(ids[:2]) == "h\ufffd"


def test_an_emoji_anywhere_in_a_reply_leaves_the_text_after_it_whole(tiny_model):
    """An emoji of four tokens, at every place the decoder may start again from: up to tenslib-python 0.2.2 no text came
    after some of them until the reply ended, and then with letters twice."""
    tok = Tokenizer.open(tiny_model)
    for before in range(40):
        text = "m" * before + "\U0001f9a1" + "and Ratty had a lovely picnic by the river, and then went home"
        ids = tok.encode(text, add_special=False)
        assert len(ids) == len(text.encode())
        stream = tok.stream()
        live = "".join(stream.push(i) for i in ids)
        assert (live, stream.finish()) == (text, ""), before


def test_errors_are_pythons(tmp_path, model_dir):
    with pytest.raises(FileNotFoundError):
        Tokenizer.open(tmp_path / "no-such-file.gguf")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(TokenizerError, match="no tokenizer.json"):
        Tokenizer.open(empty)
    (model_dir / "tokenizer.json").write_text("[]", encoding="utf-8")
    with pytest.raises(TokenizerError):
        Tokenizer.open(model_dir)
    assert issubclass(TokenizerError, ValueError)


def test_the_package_says_its_version():
    assert tenslib.__version__ != "0+unknown"
    assert tenslib.tokenizer.Tokenizer is Tokenizer


def test_hugging_faces_library_gives_the_same_ids(model_dir):
    """Where Hugging Face's tokenizers library is installed: the same tokenizer.json, the same ids."""
    tokenizers = pytest.importorskip("tokenizers")
    theirs = tokenizers.Tokenizer.from_str((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    ours = Tokenizer.open(model_dir / "tokenizer.json")
    for text in ["hello w<|end|>", "hello world", "h\u00e9llo, w\u00f6rld!\n\n  tabs\tand  spaces", "\u65e5\u672c\u8a9e"]:
        assert ours.encode(text, add_special=False, parse_special=True) == theirs.encode(text).ids, text
        assert ours.decode(theirs.encode(text).ids, unparse_special=True) == theirs.decode(theirs.encode(text).ids, skip_special_tokens=False), text
