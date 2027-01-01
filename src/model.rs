//! # Models: `tenslib.Model`
//!
//! A model opened in this process, answering what OpenAI's chat completions, embeddings and reranking endpoints
//! answer, through tensserve's engine: the same path `tensrun serve` takes, so tools, JSON schemas, grammars,
//! reasoning and streaming behave as they do there.
//!
//! ```text
//!   python/tenslib/model.py    Model, Reply, Piece, Stream: dicts to JSON, JSON to objects
//!     | JSON text
//!     v
//!   this module                Model (a Backend), ChatStream (a thread and a channel), pull
//!     v
//!   tensserve::Engine          a tenslib Session: chat, embeddings, reranking
//!   tensserve::EmbeddingEngine a tenslib Encoder (BERT-style models): embeddings, reranking
//! ```
//!
//! Requests and replies cross as JSON text, read into tensapi's types and written from them, so that what a request
//! may hold, and what a reply says, is tensapi's and the server's, with no second copy of it here.
//!
//! A chat runs on a thread of its own and hands its pieces over a channel. The caller's thread waits on the channel
//! with the GIL let go of, a tenth of a second at a time, and looks for Python's signals after each wait and each
//! piece, so that Ctrl-C stops a reply however fast the pieces come. Stopping (Ctrl-C, `close` from any thread, or a
//! stream dropped) sets the cancel flag the engine's callback reads, and which it is asked for while it reads a prompt or waits; the
//! engine then ends the reply. A download
//! (`pull`) runs the same way: on a thread of its own, its progress handed to the caller's thread, which calls the
//! callback and looks for signals, and stops the download when either raises.
//!
//! A panic in the library is caught where the work runs and raised as a `TenslibError`. Uncaught, it would reach
//! Python as pyo3's `PanicException`, which derives from `BaseException`, so that `except Exception` misses it.

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use pyo3::exceptions::{PyFileNotFoundError, PyOSError};
use pyo3::prelude::*;
use pyo3::types::PyType;
use serde_json::{Value, json};
use tenslib::hub::{Environment, Hub, HubRef, Located};
use tenslib::session::{DeviceChoice, DraftOptions, ExpertStore, LOOKUP_TOKENS, Session, SessionOptions};
use tensserve::tensapi::chat::ChatRequest;
use tensserve::tensapi::embeddings::EmbeddingRequest;
use tensserve::tensapi::rerank::RerankRequest;
use tensserve::{Backend, EmbeddingEngine, Engine, Failure, Piece};

use crate::server::Server;

/// The error classes of `tenslib.errors` (`TenslibError` and `RequestError`), given by the package when it is
/// imported ([`set_errors`]), so that the errors raised here are the ones Python code catches.
static ERRORS: OnceLock<(Py<PyType>, Py<PyType>)> = OnceLock::new();

/// Takes the package's error classes: `TenslibError`, and `RequestError` (a refused request, with OpenAI's error
/// fields as attributes).
#[pyfunction]
pub(crate) fn set_errors(general: Bound<'_, PyType>, request: Bound<'_, PyType>) {
    let _ = ERRORS.set((general.unbind(), request.unbind()));
}

/// A `TenslibError` with `message`.
fn error(py: Python<'_>, message: impl Into<String>) -> PyErr {
    let message = message.into();
    match ERRORS.get() {
        Some((general, _)) => match general.bind(py).call1((message.clone(),)) {
            Ok(value) => PyErr::from_value(value),
            Err(e) => e,
        },
        None => pyo3::exceptions::PyRuntimeError::new_err(message),
    }
}

/// A `RequestError` for a refused request: OpenAI's error fields (`status`, `type`, `param`, `code`) as attributes,
/// its message as the text.
fn refused(py: Python<'_>, status: u16, error_object: &Value) -> PyErr {
    let message = error_object.get("message").and_then(Value::as_str).unwrap_or("the request was refused").to_string();
    let Some((_, request)) = ERRORS.get() else {
        return pyo3::exceptions::PyValueError::new_err(message);
    };
    let made = request.bind(py).call1((message,)).and_then(|value| {
        value.setattr("status", status)?;
        for key in ["type", "param", "code"] {
            // A string field as its text (not its JSON, escapes and all); a number (a code may be one) as its digits.
            let field = error_object.get(key).filter(|v| !v.is_null()).map(|v| match v.as_str() {
                Some(text) => text.to_string(),
                None => v.to_string(),
            });
            value.setattr(key, field)?;
        }
        Ok(value)
    });
    match made {
        Ok(value) => PyErr::from_value(value),
        Err(e) => e,
    }
}

/// A refused request as the status and OpenAI's error object, to send over a channel.
fn failure_parts(failure: &Failure) -> (u16, Value) {
    (failure.status, serde_json::to_value(&*failure.error).unwrap_or(Value::Null))
}

/// A request that could not be read, refused as the server refuses it (400, `invalid_request_error`).
fn unreadable(py: Python<'_>, what: &str, error: &serde_json::Error) -> PyErr {
    let (status, object) = failure_parts(&Failure::invalid(None, format!("the {what} could not be read: {error}")));
    refused(py, status, &object)
}

/// What a panic said, for the error that takes its place.
fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    match (panic.downcast_ref::<&str>(), panic.downcast_ref::<String>()) {
        (Some(text), _) => (*text).to_string(),
        (_, Some(text)) => text.clone(),
        _ => "a panic".to_string(),
    }
}

/// `work`'s result, a panic in it becoming the error `failed` makes of its message.
fn caught<T, E>(work: impl FnOnce() -> Result<T, E>, failed: impl FnOnce(String) -> E) -> Result<T, E> {
    std::panic::catch_unwind(AssertUnwindSafe(work)).unwrap_or_else(|panic| Err(failed(panic_message(&*panic))))
}

/// Why a model could not be opened.
enum Unopened {
    /// tenslib's error: a file that cannot be read is an `OSError`, the rest a `TenslibError`.
    Library(tenslib::Error),
    /// Anything else (a panic among them), a `TenslibError`.
    Other(String),
}

/// An [`Unopened`] as Python's error: an I/O error as an `OSError` with its errno and file (Python makes it the
/// subclass the errno names, such as `PermissionError`), as the tokenizer raises it.
fn unopened(py: Python<'_>, why: Unopened) -> PyErr {
    match why {
        Unopened::Library(tenslib::Error::Io { path, source }) => match source.raw_os_error() {
            Some(errno) => PyOSError::new_err((errno, source.to_string(), path.display().to_string())),
            None => PyOSError::new_err(format!("{}: {source}", path.display())),
        },
        // An I/O error deeper down (mapping the file into memory, say), whose message names the file.
        Unopened::Library(other) => match io_errno(&other) {
            Some(errno) => PyOSError::new_err((errno, other.to_string())),
            None => error(py, other.to_string()),
        },
        Unopened::Other(text) => error(py, text),
    }
}

/// The operating system's error number of the I/O error among `error`'s sources, if there is one.
fn io_errno(error: &(dyn std::error::Error + 'static)) -> Option<i32> {
    let mut next = Some(error);
    while let Some(e) = next {
        if let Some(io) = e.downcast_ref::<std::io::Error>() {
            return io.raw_os_error();
        }
        next = e.source();
    }
    None
}

impl From<tenslib::Error> for Unopened {
    fn from(e: tenslib::Error) -> Self {
        Unopened::Library(e)
    }
}

/// How a model is run, as `tenslib.Model` takes it.
struct Opening {
    device: DeviceChoice,
    /// `fast`, `exact` or `fp4` (the fast mode with prompts read in 4 bits).
    mode: String,
    context: Option<usize>,
    gpu_weight_bytes: Option<u64>,
    chat_template: Option<String>,
    thinking: Option<bool>,
    /// The model's projector file (its vision tower), for requests with pictures.
    projector: Option<PathBuf>,
    /// A model that proposes tokens, and the most it proposes at a time.
    draft: Option<(PathBuf, usize)>,
    /// The most tokens the model's own MTP block proposes at a time.
    mtp: Option<usize>,
    expert_store: ExpertStore,
    /// The memory for the keys and values of conversations the model moved on from.
    prompt_cache_bytes: usize,
}

/// `gib` GiB in bytes, or what is wrong with it as an amount for `what`.
fn gib(what: &str, gib: f64) -> Result<u64, String> {
    if gib.is_finite() && gib >= 0.0 {
        Ok((gib * f64::from(1u32 << 30)) as u64)
    } else {
        Err(format!("{what} {gib} is not an amount of memory"))
    }
}

/// The device a name means: `auto`, `cpu`, `cuda` (the first GPU), `cuda:N` or `metal`.
fn device(name: &str) -> Result<DeviceChoice, String> {
    match name {
        "auto" => Ok(DeviceChoice::Auto),
        "cpu" => Ok(DeviceChoice::Cpu),
        "cuda" => Ok(DeviceChoice::Cuda(0)),
        "metal" => Ok(DeviceChoice::Metal),
        _ => name
            .strip_prefix("cuda:")
            .and_then(|n| n.parse().ok())
            .map(DeviceChoice::Cuda)
            .ok_or_else(|| format!("device {name:?}: auto, cpu, cuda, cuda:N or metal")),
    }
}

/// What an opened model is, for `Model.info`.
struct About {
    kind: &'static str,
    device: String,
    warnings: Vec<String>,
}

/// Opens `path` as tensrun does: a BERT-style encoder (embeddings and reranking only) as an [`EmbeddingEngine`], any
/// other model as a session in an [`Engine`] that answers chat, embeddings (a model that pools) and reranking (a
/// model made for it).
fn open(path: &Path, id: &str, how: &Opening) -> Result<(Arc<dyn Backend>, About), Unopened> {
    let precision = match how.mode.as_str() {
        "fast" | "fp4" => tenslib::model::Precision::Fast,
        "exact" => tenslib::model::Precision::Exact,
        mode => return Err(Unopened::Other(format!("mode {mode:?}: fast, exact or fp4"))),
    };
    let q8 = tenslib::model::kv_cache::CacheType::Q8_0;
    let options = SessionOptions {
        device: how.device,
        n_ctx: how.context,
        gpu_weight_bytes: how.gpu_weight_bytes,
        chat_template: how.chat_template.clone(),
        precision,
        fp4_prompts: how.mode == "fp4",
        // As tensrun: prompt lookup and draft tables propose, and the cache is Q8_0 where it can be (F16, quietly,
        // where it cannot). The replies are the model's own either way. A draft model or the MTP block proposes where
        // it is asked for, in place of prompt lookup.
        lookup: (how.draft.is_none() && how.mtp.is_none()).then_some(LOOKUP_TOKENS),
        draft: how.draft.clone().map(|(path, max_tokens)| DraftOptions { path, parts: Vec::new(), max_tokens }),
        mtp: how.mtp,
        projector: how.projector.clone(),
        expert_store: how.expert_store,
        prompt_cache_bytes: how.prompt_cache_bytes,
        cache_types: (q8, q8),
        cache_types_preferred: true,
        ..SessionOptions::default()
    };

    let encoder = if path.is_dir() {
        if tenslib::encoder::is_directory_encoder(path) {
            Some(tenslib::encoder::Encoder::open(path, &options.read)?)
        } else {
            None
        }
    } else if path.extension().is_some_and(|e| e == "gguf") {
        let file = tenslib::formats::gguf::read_file(path, &options.read)?;
        if tenslib::encoder::Encoder::is_encoder(&file) {
            Some(tenslib::encoder::Encoder::from_file(&file, path)?)
        } else {
            None
        }
    } else {
        None
    };
    if let Some(mut encoder) = encoder {
        let device = encoder.place_on(how.device)?;
        let reranking = encoder.can_rerank();
        let about = About { kind: "embedding", device, warnings: Vec::new() };
        return Ok((Arc::new(EmbeddingEngine::new(encoder, id).reranking(reranking)), about));
    }
    let session = Session::open(path, options)?;
    let about = About { kind: "chat", device: session.device().to_string(), warnings: session.warnings().to_vec() };
    let engine = Engine::new(session, id).thinking(how.thinking).embeddings(true).reranking(true);
    Ok((Arc::new(engine), about))
}

/// A model opened in this process.
#[pyclass(frozen, module = "tenslib._native")]
pub(crate) struct Model {
    backend: Arc<dyn Backend>,
    id: String,
    path: PathBuf,
    about: About,
}

#[pymethods]
impl Model {
    /// Opens the model at `path` (a GGUF file, the first part of a split one, or a Hugging Face model directory) as
    /// `id`. `device`: `auto`, `cpu`, `cuda` or `cuda:N`; `mode`: `fast`, `exact` or `fp4`; `context`: the context
    /// length in tokens (the model's own, fitted to the GPU, when None); `gpu_memory_gb`: the most GPU memory for
    /// the weights; `chat_template`: a Jinja template in place of the model's; `thinking`: the template's
    /// `enable_thinking` when a request does not say; `projector`: the model's projector file, for pictures; `draft`: a
    /// smaller model that proposes up to `draft_max` tokens at a time; `mtp`: how many the model's own MTP block proposes;
    /// `expert_store`: GiB of GPU memory for the experts in use (0 for none), chosen when None; `prompt_cache`: GiB of the
    /// computer's memory for the conversations the model moved on from.
    #[new]
    #[pyo3(signature = (path, id, *, device = "auto", mode = "fast", context = None, gpu_memory_gb = None,
        chat_template = None, thinking = None, projector = None, draft = None, draft_max = 3, mtp = None,
        expert_store = None, prompt_cache = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        id: String,
        device: &str,
        mode: &str,
        context: Option<usize>,
        gpu_memory_gb: Option<f64>,
        chat_template: Option<String>,
        thinking: Option<bool>,
        projector: Option<PathBuf>,
        draft: Option<PathBuf>,
        draft_max: usize,
        mtp: Option<usize>,
        expert_store: Option<f64>,
        prompt_cache: f64,
    ) -> PyResult<Self> {
        for file in [Some(&path), projector.as_ref(), draft.as_ref()].into_iter().flatten() {
            if !file.exists() {
                let name = file.display().to_string();
                return Err(PyFileNotFoundError::new_err((2, "No such file or directory", name)));
            }
        }
        if draft_max == 0 || mtp == Some(0) {
            return Err(error(py, "draft_max and mtp: at least one token at a time"));
        }
        let gpu_weight_bytes = gpu_memory_gb.map(|n| gib("gpu_memory_gb", n)).transpose().map_err(|e| error(py, e))?;
        let expert_store = match expert_store.map(|n| gib("expert_store", n)).transpose().map_err(|e| error(py, e))? {
            None => ExpertStore::Auto,
            Some(0) => ExpertStore::Off,
            Some(bytes) => ExpertStore::Bytes(bytes),
        };
        if context == Some(0) {
            return Err(error(py, "context 0: a model needs a context of at least one token"));
        }
        let how = Opening {
            device: self::device(device).map_err(|e| error(py, e))?,
            mode: mode.to_string(),
            context,
            gpu_weight_bytes,
            chat_template,
            thinking,
            projector,
            draft: draft.map(|path| (path, draft_max)),
            mtp,
            expert_store,
            prompt_cache_bytes: gib("prompt_cache", prompt_cache).map_err(|e| error(py, e))? as usize,
        };
        let opened = py
            .detach(|| caught(|| open(&path, &id, &how), |panic| Unopened::Other(format!("tenslib failed: {panic}"))));
        let (backend, about) = opened.map_err(|why| unopened(py, why))?;
        Ok(Model { backend, id, path, about })
    }

    /// Serves the model at `address` (`127.0.0.1:8080`; port 0 takes a free one) on a thread of its own, until closed.
    #[pyo3(signature = (address, *, api_key = None, chat_page = true))]
    fn serve(&self, address: &str, api_key: Option<String>, chat_page: bool) -> PyResult<Server> {
        Server::start(Arc::clone(&self.backend), address, api_key, chat_page)
    }

    /// Starts a chat completion for the request (`ChatRequest` as JSON text): a [`ChatStream`] that gives its pieces
    /// and then its reply.
    fn chat(&self, py: Python<'_>, request: &str) -> PyResult<ChatStream> {
        let mut request: ChatRequest = serde_json::from_str(request).map_err(|e| unreadable(py, "request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let (sender, receiver) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let backend = Arc::clone(&self.backend);
        let stop = Arc::clone(&cancel);
        std::thread::Builder::new()
            .name("tenslib-chat".to_string())
            .spawn(move || {
                let mut event = |piece: Piece<'_>| -> bool {
                    if stop.load(Ordering::Relaxed) {
                        return false;
                    }
                    let out = match piece {
                        Piece::Reasoning(text) => Out::new("reasoning", text),
                        Piece::Answer(text) => Out::new("answer", text),
                        Piece::ToolCall { index, opening, arguments } => Out {
                            kind: "tool_call",
                            text: arguments.to_string(),
                            index: Some(index),
                            id: opening.map(|o| o.0.to_string()),
                            name: opening.map(|o| o.1.to_string()),
                        },
                        // A piece a later tensserve adds: not given until this package knows it.
                        _ => return true,
                    };
                    sender.send(Event::Piece(out)).is_ok()
                };
                let result = caught(
                    || backend.chat_while(&request, &|| !stop.load(Ordering::Relaxed), &mut event),
                    |panic| Failure::server(format!("the model failed: {panic}")),
                );
                let done = result.map(|reply| {
                    json!({
                        "content": reply.content,
                        "reasoning": reply.reasoning,
                        "tool_calls": reply.tool_calls,
                        "finish_reason": reply.finish_reason,
                        "usage": reply.usage,
                        "timings": reply.timings,
                    })
                    .to_string()
                });
                let _ = sender.send(Event::Done(done.map_err(|f| failure_parts(&f))));
            })
            .map_err(|e| error(py, format!("cannot start the reply's thread: {e}")))?;
        Ok(ChatStream {
            receiver: Mutex::new(receiver),
            cancel,
            finished: AtomicBool::new(false),
            reply: Mutex::new(None),
        })
    }

    /// The embeddings of a request (`EmbeddingRequest` as JSON text), as OpenAI's response in JSON text.
    fn embed(&self, py: Python<'_>, request: &str) -> PyResult<String> {
        let mut request: EmbeddingRequest = serde_json::from_str(request).map_err(|e| unreadable(py, "request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let backend = Arc::clone(&self.backend);
        let failed = |panic: String| Failure::server(format!("the model failed: {panic}"));
        match py.detach(move || caught(|| backend.embed(&request), failed)) {
            Ok(response) => Ok(serde_json::to_string(&response).unwrap_or_default()),
            Err(failure) => {
                let (status, object) = failure_parts(&failure);
                Err(refused(py, status, &object))
            }
        }
    }

    /// The scores of a reranking request (`RerankRequest` as JSON text), as the answer in JSON text.
    fn rerank(&self, py: Python<'_>, request: &str) -> PyResult<String> {
        let mut request: RerankRequest = serde_json::from_str(request).map_err(|e| unreadable(py, "request", &e))?;
        if request.model.is_empty() {
            request.model.clone_from(&self.id);
        }
        let backend = Arc::clone(&self.backend);
        let failed = |panic: String| Failure::server(format!("the model failed: {panic}"));
        match py.detach(move || caught(|| backend.rerank(&request), failed)) {
            Ok(answer) => Ok(serde_json::to_string(&answer).unwrap_or_default()),
            Err(failure) => {
                let (status, object) = failure_parts(&failure);
                Err(refused(py, status, &object))
            }
        }
    }

    /// What the model is, as JSON text: the engine's description (`/tensrun/v1/info`'s), and `id`, `path`, `kind`
    /// (`chat` or `embedding`), `device` and `warnings`.
    fn info(&self) -> String {
        let mut info = self.backend.info();
        if !info.is_object() {
            info = json!({});
        }
        if let Some(object) = info.as_object_mut() {
            object.insert("id".to_string(), json!(self.id));
            object.insert("path".to_string(), json!(self.path.display().to_string()));
            object.insert("kind".to_string(), json!(self.about.kind));
            object.insert("device".to_string(), json!(self.about.device));
            object.insert("warnings".to_string(), json!(self.about.warnings));
        }
        info.to_string()
    }
}

/// A piece of a reply, as it crosses the channel.
struct Out {
    kind: &'static str,
    text: String,
    index: Option<usize>,
    id: Option<String>,
    name: Option<String>,
}

impl Out {
    fn new(kind: &'static str, text: &str) -> Self {
        Out { kind, text: text.to_string(), index: None, id: None, name: None }
    }
}

/// What the reply's thread sends: a piece, then the reply (as JSON text) or the refusal.
enum Event {
    Piece(Out),
    Done(Result<String, (u16, Value)>),
}

/// A chat reply under way: iterating gives its pieces as `(kind, text, index, id, name)` tuples; when it ends,
/// `reply` holds the whole reply as JSON text. Frozen, its state in atomics and locks, so that another thread may
/// `close` it, or read `reply`, while one iterates.
#[pyclass(frozen, module = "tenslib._native")]
pub(crate) struct ChatStream {
    receiver: Mutex<Receiver<Event>>,
    cancel: Arc<AtomicBool>,
    /// The iteration has ended: the reply given, refused, stopped or closed.
    finished: AtomicBool,
    reply: Mutex<Option<String>>,
}

impl ChatStream {
    /// Ends the iteration and stops the reply.
    fn stop(&self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.finished.store(true, Ordering::Relaxed);
    }

    /// The next event, waited for without the GIL, or None once the stream has finished (closed, perhaps from another
    /// thread, while this one waited). Python's signals are looked at after each tenth of a second of waiting and
    /// after each event: a signal's exception (Ctrl-C's `KeyboardInterrupt`) stops the reply and is raised.
    fn next_event(&self, py: Python<'_>) -> PyResult<Option<Event>> {
        loop {
            if self.finished.load(Ordering::Relaxed) {
                return Ok(None);
            }
            let receiver = &self.receiver;
            let got = py
                .detach(|| receiver.lock().unwrap_or_else(|e| e.into_inner()).recv_timeout(Duration::from_millis(100)));
            if let Err(e) = py.check_signals() {
                self.stop();
                return Err(e);
            }
            match got {
                Ok(_) if self.finished.load(Ordering::Relaxed) => return Ok(None),
                Ok(event) => return Ok(Some(event)),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    self.stop();
                    return Err(error(py, "the reply ended without an answer (its thread stopped)"));
                }
            }
        }
    }
}

#[pymethods]
impl ChatStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next piece, as `(kind, text, index, id, name)`; the end of the reply ends the iteration.
    #[allow(clippy::type_complexity)]
    fn __next__(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<(&'static str, String, Option<usize>, Option<String>, Option<String>)>> {
        match self.next_event(py)? {
            None => Ok(None),
            Some(Event::Piece(out)) => Ok(Some((out.kind, out.text, out.index, out.id, out.name))),
            Some(Event::Done(Ok(reply))) => {
                *self.reply.lock().unwrap_or_else(|e| e.into_inner()) = Some(reply);
                self.finished.store(true, Ordering::Relaxed);
                Ok(None)
            }
            Some(Event::Done(Err((status, object)))) => {
                self.finished.store(true, Ordering::Relaxed);
                Err(refused(py, status, &object))
            }
        }
    }

    /// Waits for the end of the reply, the pieces not given, and returns the reply as JSON text.
    fn wait(&self, py: Python<'_>) -> PyResult<String> {
        while self.__next__(py)?.is_some() {}
        self.reply().ok_or_else(|| error(py, "the reply was stopped before it ended"))
    }

    /// The whole reply as JSON text, once the iteration has ended; None before, and if it was stopped.
    #[getter]
    fn reply(&self) -> Option<String> {
        self.reply.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Stops the reply (the engine ends it at the next token) and ends the iteration, from any thread.
    fn close(&self) {
        self.stop();
    }
}

impl Drop for ChatStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

/// What a download's thread sends: its progress, then where the model is or why not.
enum Fetched {
    Progress(&'static str, String, Option<u64>, Option<u64>),
    Done(Result<PathBuf, String>),
}

/// Finds the model a Hugging Face repository name means (`org/name:Q4_K_M`, `org/name:path/file.gguf@rev`) and
/// downloads it into the Hugging Face cache where it is not there: with `cached_first`, a copy already in the cache
/// is used without asking the Hub; without, the Hub's listing decides, so that a newer commit is fetched. Returns
/// the path to open. `progress`, when given, is called as `progress(event, file, done, total)` with `event` one of
/// `have`, `receiving` and `received`.
///
/// The download runs on a thread of its own; this one calls `progress` and looks for Python's signals. An exception
/// from either (Ctrl-C's `KeyboardInterrupt`, or one `progress` raises) stops the download within a mebibyte and is
/// raised; what arrived stays in the cache, and the next pull resumes it.
#[pyfunction]
#[pyo3(signature = (name, *, cached_first = true, progress = None))]
pub(crate) fn pull(py: Python<'_>, name: &str, cached_first: bool, progress: Option<Py<PyAny>>) -> PyResult<String> {
    let Some(hub) = HubRef::parse(name) else {
        let (status, object) = failure_parts(&Failure::invalid(
            None,
            format!("{name:?} is not a Hugging Face repository name (org/name, org/name:Q4_K_M, org/name:file.gguf)"),
        ));
        return Err(refused(py, status, &object));
    };
    let (sender, receiver) = mpsc::channel();
    // In a lock only to be waited on without the GIL (a Receiver cannot be lent to another thread otherwise).
    let receiver = Mutex::new(receiver);
    let stop = Arc::new(AtomicBool::new(false));
    let (flag, name) = (Arc::clone(&stop), name.to_string());
    let reporting = progress.is_some();
    let thread = std::thread::Builder::new()
        .name("tenslib-pull".to_string())
        .spawn(move || {
            let events = sender.clone();
            let found = caught(
                || -> Result<PathBuf, String> {
                    let env = Environment::from_process();
                    match tenslib::hub::locate(&hub, &env, cached_first).map_err(|e| e.to_string())? {
                        Located::Here(path) => Ok(path),
                        Located::Fetch(plan) => {
                            let agent = format!("tenslib-python/{}", env!("CARGO_PKG_VERSION"));
                            let mut report = |p: tenslib::hub::Progress<'_>| {
                                if !reporting {
                                    return;
                                }
                                let (event, file, done, total) = match p {
                                    tenslib::hub::Progress::Have { file } => ("have", file, None, None),
                                    tenslib::hub::Progress::Receiving { file, done, total } => {
                                        ("receiving", file, Some(done), total)
                                    }
                                    tenslib::hub::Progress::Received { file } => ("received", file, None, None),
                                    _ => return,
                                };
                                let _ = events.send(Fetched::Progress(event, file.to_string(), done, total));
                            };
                            Hub::with_user_agent(&env, &agent)
                                .stop_when(flag)
                                .fetch(&plan, &mut report)
                                .map_err(|e| e.to_string())
                        }
                        _ => Err(format!("{name}: found in a way this version of tenslib-python does not know")),
                    }
                },
                |panic| format!("tenslib failed: {panic}"),
            );
            let _ = sender.send(Fetched::Done(found));
        })
        .map_err(|e| error(py, format!("cannot start the download's thread: {e}")))?;
    // Stops the download, waits for its thread (it ends within a mebibyte), and raises `raised`.
    let abandon = |py: Python<'_>, raised: PyErr| -> PyResult<String> {
        stop.store(true, Ordering::Relaxed);
        let _ = py.detach(|| thread.join());
        Err(raised)
    };
    loop {
        let got =
            py.detach(|| receiver.lock().unwrap_or_else(|e| e.into_inner()).recv_timeout(Duration::from_millis(100)));
        if let Err(e) = py.check_signals() {
            return abandon(py, e);
        }
        match got {
            Ok(Fetched::Progress(event, file, done, total)) => {
                if let Some(callback) = &progress
                    && let Err(e) = callback.call1(py, (event, file, done, total))
                {
                    return abandon(py, e);
                }
            }
            Ok(Fetched::Done(found)) => return found.map(|path| path.display().to_string()).map_err(|e| error(py, e)),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return Err(error(py, "the download's thread stopped")),
        }
    }
}
