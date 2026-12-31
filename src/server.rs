//! A model served over HTTP from this process: tensserve's server (the one behind `tensrun serve`) on a thread of its own.
//!
//! The server answers from the same engine as `Model.chat`, so both can be used at once: one request runs at a time, and
//! the others wait. Its threads never touch Python, so it answers while Python works or waits.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use tensserve::{Backend, Listener, Options};

/// A server that is running, or has been closed. It runs until `close`, or the end of the process: a server whose
/// Python object is forgotten goes on.
#[pyclass(frozen, module = "tenslib._native")]
pub(crate) struct Server {
    address: String,
    stop: Arc<AtomicBool>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl Server {
    /// Listens on `address` and answers from `backend`. The address is taken before this returns, so a port in use is
    /// an `OSError` here, with its errno.
    pub(crate) fn start(
        backend: Arc<dyn Backend>,
        address: &str,
        api_key: Option<String>,
        chat_page: bool,
    ) -> PyResult<Self> {
        let failed = |e: std::io::Error| match e.raw_os_error() {
            Some(errno) => PyOSError::new_err((errno, format!("cannot listen on {address}: {e}"))),
            None => PyOSError::new_err(format!("cannot listen on {address}: {e}")),
        };
        let listener = Listener::tcp(address).map_err(failed)?;
        let mut options = Options::default()
            .with_server(concat!("tenslib-python/", env!("CARGO_PKG_VERSION")))
            .with_chat_page(chat_page);
        options.api_key = api_key;
        let address = listener.address();
        let server = tensserve::Server::new(backend, options);
        let stop = server.stopper();
        let thread = std::thread::Builder::new()
            .name("tenslib-serve".to_string())
            .spawn(move || {
                let _ = server.serve(listener);
            })
            .map_err(failed)?;
        Ok(Server { address, stop, thread: Mutex::new(Some(thread)) })
    }

    /// Whether the server's thread has ended, its address given back.
    fn ended(&self) -> bool {
        self.thread.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_none_or(JoinHandle::is_finished)
    }
}

#[pymethods]
impl Server {
    /// Where it listens: `http://127.0.0.1:8080`.
    #[getter]
    fn address(&self) -> &str {
        &self.address
    }

    /// Whether it still answers.
    #[getter]
    fn running(&self) -> bool {
        !self.ended()
    }

    /// Stops the server and waits for its end: a reply under way ends at its next token.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        self.stop.store(true, Ordering::Relaxed);
        self.wait(py)
    }

    /// Waits until the server ends (closed from another thread). A signal's exception (Ctrl-C's `KeyboardInterrupt`)
    /// stops the server and is raised.
    fn wait(&self, py: Python<'_>) -> PyResult<()> {
        while !self.ended() {
            py.detach(|| std::thread::sleep(Duration::from_millis(20)));
            if let Err(e) = py.check_signals() {
                self.stop.store(true, Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    }
}
