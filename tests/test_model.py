"""tenslib.Model on the tiny model conftest.py writes (two blocks, random weights, a byte-level vocabulary): what each
call gives, the streams, the errors. Its replies are nonsense; the tests look at what the package does with them."""

import _thread
import json
import os
import shutil
import threading
import time

import pytest

import tenslib
from tenslib import Model, Piece, Reply, RequestError, Stream, TenslibError

# A reply of letters only, which cannot end before max_tokens: the tiny model's random weights may otherwise draw
# the end of a reply early (a request without a seed or temperature 0 is drawn anew each time).
LETTERS = {"grammar": "root ::= [a-z] root"}

LOOKUP_TOOL = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "Looks a word up.",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string", "enum": ["x", "y"]}},
            "required": ["q"],
        },
    },
}


@pytest.fixture(scope="module")
def model(tiny_model):
    return Model(tiny_model, device="cpu")


def test_a_model_opens_and_says_what_it_is(model, tiny_model):
    info = model.info
    assert (info["id"], info["kind"], info["device"]) == ("tiny-llama", "chat", "cpu")
    assert info["path"] == str(tiny_model)
    assert isinstance(info["warnings"], list)
    assert "tiny-llama" in repr(model)
    assert model.tokenizer.encode("Hi", add_special=False) == [ord("H"), ord("i")]


def test_a_reply_has_openais_fields(model):
    reply = model.chat([{"role": "user", "content": "Hello"}], max_tokens=8, seed=1)
    assert isinstance(reply, Reply)
    assert isinstance(reply.content, str) and reply.reasoning == ""
    assert (reply.finish_reason, reply.usage["completion_tokens"]) == ("length", 8)
    assert reply.tool_calls == []


def test_a_string_is_one_user_message(model):
    a = model.chat("Hello", max_tokens=8, temperature=0)
    b = model.chat([{"role": "user", "content": "Hello"}], max_tokens=8, temperature=0)
    assert a.content == b.content


def test_the_exact_mode_gives_the_same_reply_every_time(tiny_model):
    exact = Model(tiny_model, device="cpu", mode="exact")
    replies = {exact.chat("Hello", max_tokens=10, seed=3).content for _ in range(3)}
    assert len(replies) == 1


def test_a_stream_gives_the_reply_in_pieces(model):
    stream = model.chat("Hello", max_tokens=12, temperature=0, stream=True)
    assert isinstance(stream, Stream)
    pieces = list(stream)
    assert pieces and all(isinstance(p, Piece) and p.kind == "answer" for p in pieces)
    assert stream.reply is not None
    assert "".join(p.text for p in pieces) == stream.reply.content
    assert stream.reply.content == model.chat("Hello", max_tokens=12, temperature=0).content


def test_leaving_a_stream_stops_it_and_the_model_answers_the_next_request(model):
    with model.chat("Hello", max_tokens=200, temperature=0, stream=True) as stream:
        for _ in stream:
            break
    assert stream.reply is None
    assert model.chat("Hello", max_tokens=4, **LETTERS).usage["completion_tokens"] == 4


def test_a_json_schema_holds_the_reply_to_its_form(model):
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}, "required": ["a"],
              "additionalProperties": False}
    reply = model.chat("Hello", max_tokens=100, seed=1,
                       response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}})
    assert reply.finish_reason == "stop"
    assert isinstance(json.loads(reply.content)["a"], bool)


def test_a_tool_call_comes_whole_and_in_pieces(model):
    reply = model.chat("Hello", max_tokens=120, seed=1, tools=[LOOKUP_TOOL], tool_choice="required")
    assert reply.finish_reason == "tool_calls"
    (call,) = reply.tool_calls
    assert call["type"] == "function" and call["function"]["name"] == "lookup"
    assert json.loads(call["function"]["arguments"])["q"] in ("x", "y")

    stream = model.chat("Hello", max_tokens=120, seed=1, tools=[LOOKUP_TOOL], tool_choice="required", stream=True)
    pieces = [p for p in stream if p.kind == "tool_call"]
    assert pieces[0].name == "lookup" and pieces[0].id and pieces[0].index == 0
    assert all(p.id is None for p in pieces[1:])
    assert "".join(p.text for p in pieces) == stream.reply.tool_calls[0]["function"]["arguments"]


def test_requests_run_one_at_a_time_from_many_threads(model):
    replies = []

    def ask():
        replies.append(model.chat("Hello", max_tokens=6, temperature=0).content)

    threads = [threading.Thread(target=ask) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(replies) == 4 and len(set(replies)) == 1


def test_a_refused_request_is_a_request_error_with_openais_fields(model):
    with pytest.raises(RequestError) as caught:
        model.chat([{"role": "user"}])
    error = caught.value
    assert isinstance(error, ValueError) and isinstance(error, TenslibError)
    assert (error.status, error.type, error.param) == (400, "invalid_request_error", "messages[0]")
    # A chat model makes no embeddings: refused as the server refuses it.
    with pytest.raises(RequestError):
        model.embed(["a"])


def test_messages_must_be_a_list_or_a_string(model):
    with pytest.raises(TypeError):
        model.chat({"role": "user", "content": "Hello"})


def test_what_cannot_be_opened_is_said(tmp_path, tiny_model):
    with pytest.raises(FileNotFoundError):
        Model(tmp_path / "missing.gguf")
    with pytest.raises(TenslibError, match="device"):
        Model(tiny_model, device="tpu")
    with pytest.raises(TenslibError, match="mode"):
        Model(tiny_model, mode="fastest")
    broken = tmp_path / "broken.gguf"
    broken.write_bytes(b"GGUF" + b"\0" * 20)
    with pytest.raises(TenslibError):
        Model(broken)


def test_a_model_opens_by_its_hub_name_from_the_cache_without_the_network(tmp_path, tiny_model, monkeypatch):
    # The Hugging Face cache's layout, as huggingface_hub writes it: a repository's folder, its refs/main naming a
    # commit, and the snapshot of that commit holding the file.
    commit = "0123456789abcdef0123456789abcdef01234567"
    repo = tmp_path / "hub" / "models--tens-test--tiny"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(commit)
    snapshot = repo / "snapshots" / commit
    snapshot.mkdir(parents=True)
    shutil.copy(tiny_model, snapshot / "tiny-F32.gguf")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pulled = Model.pull("tens-test/tiny:F32", device="cpu")
    assert pulled.path == snapshot / "tiny-F32.gguf" and pulled.id == "tens-test/tiny:F32"
    assert pulled.chat("Hello", max_tokens=3, **LETTERS).usage["completion_tokens"] == 3
    with pytest.raises(RequestError):
        tenslib.pull("not a repository name")


# A reply that never ends of itself: letters, one after another, until max_tokens.
FOREVER = {"max_tokens": 100000, **LETTERS}


def test_a_stream_closed_from_another_thread_stops(model):
    # A whole reply (until the context is full) measured first, since a fixed timer would race it on a fast machine;
    # the stream is then closed from another thread a tenth of that time in, while this one waits for a piece.
    began = time.monotonic()
    whole_pieces = sum(1 for _ in model.chat("Hello", stream=True, **FOREVER))
    whole = time.monotonic() - began
    stream = model.chat("Hello", stream=True, **FOREVER)
    seen = []
    threading.Timer(whole / 10, lambda: (seen.append(stream.reply), stream.close())).start()
    pieces = sum(1 for _ in stream)
    assert 0 < pieces < whole_pieces, (pieces, whole_pieces)
    assert seen == [None] and stream.reply is None
    assert model.chat("Hello", max_tokens=3, **LETTERS).usage["completion_tokens"] == 3


def test_ctrl_c_stops_a_whole_reply_while_its_pieces_come(model):
    # The reply runs until the context is full (2,048 tokens): how long that takes is measured first, since a fixed
    # timer would race it on a fast machine. Then, with pieces coming far faster than ten a second, Ctrl-C (sent a
    # tenth of that time into the waiting, while this thread is inside the library) must stop the waiting at once,
    # not when the reply is whole.
    began = time.monotonic()
    model.chat("Hello", **FOREVER)
    whole = time.monotonic() - began
    # The native stream, whose wait() is what a whole reply (chat without stream=True) waits in.
    native = model._native.chat(json.dumps({"messages": [{"role": "user", "content": "Hello"}], **FOREVER}))
    next(native)
    threading.Timer(whole / 10, _thread.interrupt_main).start()
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        native.wait()
    took = time.monotonic() - began
    assert took < whole / 2, (took, whole)
    assert model.chat("Hello", max_tokens=3, **LETTERS).usage["completion_tokens"] == 3


def test_options_and_requests_that_cannot_work_are_refused(model, tiny_model):
    with pytest.raises(TenslibError, match="context 0"):
        Model(tiny_model, device="cpu", context=0)
    with pytest.raises(TypeError, match="encoding_format"):
        model.embed("a", encoding_format="base64")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a user that permissions bind")
def test_a_model_file_that_cannot_be_read_is_an_os_error(tmp_path, tiny_model):
    locked = tmp_path / "locked.gguf"
    shutil.copy(tiny_model, locked)
    locked.chmod(0)
    with pytest.raises(PermissionError):
        Model(locked, device="cpu")
