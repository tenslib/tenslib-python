"""tenslib.Model on the tiny model conftest.py writes (two blocks, random weights, a byte-level vocabulary): what each
call gives, the streams, the errors. Its replies are nonsense; the tests look at what the package does with them."""

import _thread
import base64
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import warnings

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


def test_a_draft_guesses_ahead_and_the_exact_reply_is_the_same(tiny_model):
    # The model as its own draft: every guess of its is right. (On the CPU the exact mode may leave a draft unused, and says so.)
    alone = Model(tiny_model, device="cpu", mode="exact").chat("Hello", max_tokens=20, temperature=0)
    drafted = Model(tiny_model, device="cpu", mode="exact", draft=tiny_model, draft_max=2)
    assert drafted.chat("Hello", max_tokens=20, temperature=0).content == alone.content
    # A model without a block of its own for guessing runs without one, and says so.
    without = Model(tiny_model, device="cpu", mtp=True)
    assert any("mtp" in w.lower() or "next-token" in w.lower() for w in without.info["warnings"]), without.info
    assert without.chat("Hello", max_tokens=3, **LETTERS).usage["completion_tokens"] == 3


def test_tensruns_names_for_options_work(tiny_model):
    assert Model(tiny_model, device="cpu", ctx=64).info["context"] == Model(tiny_model, device="cpu", context=64).info["context"]
    with pytest.raises(TypeError, match="the same option"):
        Model(tiny_model, device="cpu", ctx=64, context=64)
    with pytest.raises(FileNotFoundError):
        Model(tiny_model, device="cpu", mmproj="missing.gguf")
    with pytest.raises(TenslibError, match="gpu_memory"):
        Model(tiny_model, device="cpu", gpu_memory=-1)


def ask(url, path, body=None, key=None):
    """A request to a server: its status and its body as text."""
    headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})}
    request = urllib.request.Request(url + path, data=json.dumps(body).encode() if body else None, headers=headers)
    # No proxy of the machine's settings: the server is on this one.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=60) as answer:
            return answer.status, answer.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def test_a_served_model_answers_as_the_model_does(tiny_model):
    model = Model(tiny_model, device="cpu", mode="exact", id="tiny", prompt_cache=0.1)
    body = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 8, "temperature": 0}
    with model.serve(port=0) as server:
        assert server.running and server.url.startswith("http://127.0.0.1:") and not server.url.endswith(":0")
        status, text = ask(server.url, "/v1/chat/completions", body)
        assert status == 200
        # The same reply from Python, with the server still there.
        assert json.loads(text)["choices"][0]["message"]["content"] == model.chat("Hello", max_tokens=8, temperature=0).content
        assert [m["id"] for m in json.loads(ask(server.url, "/v1/models")[1])["data"]] == ["tiny"]
        assert "<html" in ask(server.url, "/")[1]
        port = int(server.url.rsplit(":", 1)[1])
        with pytest.raises(OSError):
            model.serve(port=port)
    assert not server.running and "closed" in repr(server)
    with pytest.raises(OSError):
        ask(server.url, "/v1/models")
    # The port is free again, and a key and no page are as asked for.
    with model.serve(port=port, api_key="secret", chat_page=False) as server:
        assert ask(server.url, "/v1/chat/completions", body)[0] == 401
        assert ask(server.url, "/v1/chat/completions", body, key="secret")[0] == 200
        assert ask(server.url, "/", key="secret")[0] == 404


def test_waiting_for_a_server_ends_with_ctrl_c_or_its_close(model):
    server = model.serve(port=0)
    threading.Timer(0.2, _thread.interrupt_main).start()
    with pytest.raises(KeyboardInterrupt):
        server.wait()
    server.wait()
    assert not server.running
    server = model.serve(port=0)
    threading.Timer(0.2, server.close).start()
    server.wait()
    assert not server.running


def test_serving_to_other_computers_without_a_key_is_warned_of(model):
    from tenslib.model import _this_computer

    assert [_this_computer(h) for h in ("localhost", "127.0.0.1", "127.1.2.3", "::1", "0.0.0.0", "::", "192.168.0.2", "a.example")] == [
        True, True, True, True, False, False, False, False]
    with pytest.raises(ValueError, match="empty key"):
        model.serve(port=0, api_key="")
    # As an error, so that nothing is opened to the network by a test.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="without an api_key"):
            model.serve("0.0.0.0", 0)


# A PNG of one red pixel.
RED = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4z8AAAAMBAQD3A0FDAAAAAElFTkSuQmCC")


def test_images_go_with_the_last_user_message(tmp_path):
    from tenslib.model import _with_images

    red = base64.b64decode(RED)
    file = tmp_path / "red.png"
    file.write_bytes(red)
    asked = [{"role": "user", "content": "One"}, {"role": "assistant", "content": "Two"}, {"role": "user", "content": "Three"}]
    part = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + RED}}
    for images in ([file], [str(file)], [red], file, red):
        sent = _with_images(asked, images)
        assert sent[:2] == asked[:2] and sent[2]["content"] == [part, {"type": "text", "text": "Three"}]
    assert asked[2]["content"] == "Three"
    assert _with_images(asked, [b"\xff\xd8..."])[2]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;")
    assert _with_images(asked, ()) is asked
    with pytest.raises(ValueError, match="no user message"):
        _with_images([{"role": "system", "content": "One"}], [red])


def test_a_models_own_projector_is_found(tmp_path, tiny_model):
    from tenslib.model import _own_projector

    file = tmp_path / "model-Q4_K_M.gguf"
    file.touch()
    assert _own_projector(tmp_path) == tmp_path
    with pytest.raises(FileNotFoundError, match="mmproj"):
        _own_projector(file)
    for name in ("mmproj-model-Q8_0.gguf", "mmproj-model-F16.gguf"):
        (tmp_path / name).touch()
        assert _own_projector(file).name == name
    with pytest.raises(FileNotFoundError, match="mmproj"):
        Model(tiny_model, device="cpu", projector=True)


def test_a_model_without_a_projector_refuses_pictures(model, tmp_path):
    with pytest.raises(RequestError):
        model.chat("What is this?", images=[base64.b64decode(RED)], max_tokens=4)
    with pytest.raises(FileNotFoundError):
        model.chat("What is this?", images=[tmp_path / "missing.png"])


def test_what_cannot_be_opened_is_said(tmp_path, tiny_model):
    with pytest.raises(FileNotFoundError):
        Model(tmp_path / "missing.gguf")
    with pytest.raises(TenslibError, match="device"):
        Model(tiny_model, device="tpu")
    with pytest.raises(TenslibError, match="mode"):
        Model(tiny_model, mode="fastest")
    for option in ("projector", "draft"):
        with pytest.raises(FileNotFoundError):
            Model(tiny_model, device="cpu", **{option: tmp_path / "missing.gguf"})
    with pytest.raises(ValueError, match="expert_store"):
        Model(tiny_model, device="cpu", expert_store="some")
    with pytest.raises(TenslibError, match="expert_store"):
        Model(tiny_model, device="cpu", expert_store=-1.0)
    with pytest.raises(TenslibError, match="at least one token"):
        Model(tiny_model, device="cpu", draft=tiny_model, draft_max=0)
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


def test_a_stream_closed_while_the_prompt_is_read_lets_the_next_in(tiny_model):
    # Long enough for the engine to look whether the reply is still wanted (four times a second) well before its end.
    long, model = "A" * 9000, Model(tiny_model, device="cpu", context=16384)
    began = time.monotonic()
    model.chat(long, max_tokens=1)
    whole = time.monotonic() - began
    stream = model.chat("B" + long, stream=True, max_tokens=1)
    threading.Timer(0.05, stream.close).start()
    assert list(stream) == []
    began = time.monotonic()
    model.chat("Hello", max_tokens=1)
    took = time.monotonic() - began
    assert took < whole / 2, (took, whole)


def test_an_emoji_in_a_reply_leaves_the_text_after_it_whole(model):
    """The reply is the grammar's one text. Its emoji is four tokens, and stands where tenslib-python up to 0.2.2 gave
    the text after it late and with letters twice, in a reply that is not streamed as well."""
    text = "m" * 14 + "\U0001f9a1" + "and Ratty had a lovely picnic by the river"
    request = dict(grammar=f'root ::= "{text}"', max_tokens=120, temperature=0)
    assert model.chat("Hello", **request).content == text
    pieces = [p.text for p in model.chat("Hello", stream=True, **request)]
    assert "".join(pieces) == text and len(pieces) > 30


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


def test_embeddings_are_lists_or_an_array_of_the_same_numbers(tiny_embedder):
    np = pytest.importorskip("numpy")
    texts = ["A cat on a mat", "A kitten on a rug", "How to bake bread"]
    model = Model(tiny_embedder, device="cpu")
    lists = model.embed(texts)
    assert [len(row) for row in lists] == [32] * 3 and isinstance(lists[0][0], float)
    array = model.embed(texts, numpy=True)
    assert array.shape == (3, 32) and array.dtype == np.float32
    assert np.array_equal(array, np.array(lists, dtype=np.float32))
    assert model.embed("A cat on a mat", numpy=True).shape == (1, 32)
    array *= 2      # it is the program's own, to change


def test_an_array_without_numpy_says_what_to_install(tiny_embedder, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    model = Model(tiny_embedder, device="cpu")
    with pytest.raises(ImportError, match="pip install numpy"):
        model.embed("a", numpy=True)
    assert len(model.embed("a")[0]) == 32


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


def test_the_devices_and_their_memory(tiny_model):
    found = tenslib.devices()
    assert [d.id for d in found].count("cpu") == 1 and found[-1].id == "cpu"
    for device in found:
        assert device.name and device.name != "CPU"
        assert device.memory > 1 << 28 and 0 < device.free <= device.memory
        assert str(device).startswith(f"{device.id}: {device.name}, ") and str(device).endswith(" GB free)")
        # Its id is what a model takes, and the first is the one it takes by itself.
        assert Model(tiny_model, device=device.id, context=64).info["device"].split(":")[0] == device.id.split(":")[0]
    assert Model(tiny_model, context=64).info["device"].split(":")[0] == found[0].id.split(":")[0]


def test_a_device_whose_memory_is_not_known_says_what_it_can():
    assert str(tenslib.Device("cpu", "Processor", None, None)) == "cpu: Processor"


def test_a_macs_free_memory_is_read():
    from tenslib._devices import _free_pages

    said = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:      10.\nPages active:     5.\nPages inactive:    7.\n"
    assert _free_pages(said) == 17 * 16384
    assert _free_pages("") is None
