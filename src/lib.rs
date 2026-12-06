//! # tenslib._native: the Rust half of the Python package
//!
//! The compiled module that the Python package `tenslib` (in `python/tenslib/`) imports. It wraps the Rust library
//! tenstok, which reads a language model's tokenizer from its own files and turns text into token ids and back,
//! giving the ids the model was trained with.
//!
//! ```text
//!   Python caller
//!     |  tenslib.tokenizer.Tokenizer.open("model.gguf").encode("Hello")
//!     v
//!   python/tenslib/tokenizer.py     the names Python code imports
//!     v
//!   this module                     Python's types to Rust's and back; the GIL let go of while text is worked on
//!     v
//!   tenstok::Tokenizer              a GGUF file's vocabulary as llama.cpp tokenizes it, or a tokenizer.json as
//!                                   Hugging Face's tokenizers library does
//! ```
//!
//! What a text becomes is tenstok's: this module adds no rules of its own. It turns tenstok's errors into Python's:
//! a file that cannot be read is an `OSError` (a missing one `FileNotFoundError`), anything else a
//! `TokenizerError`, which is a `ValueError`.

use std::path::PathBuf;

use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

create_exception!(
    _native,
    TokenizerError,
    PyValueError,
    "A tokenizer's files cannot be used, or a text cannot be tokenized."
);

/// tenstok's error as Python's: an I/O error as an `OSError` with its errno and file (Python makes it the subclass
/// the errno names, such as `FileNotFoundError`), any other as a [`TokenizerError`].
fn python_error(error: tenstok::Error) -> PyErr {
    match &error {
        tenstok::Error::Io { path, source } => match source.raw_os_error() {
            Some(errno) => PyOSError::new_err((errno, source.to_string(), path.display().to_string())),
            None => PyOSError::new_err(error.to_string()),
        },
        _ => TokenizerError::new_err(error.to_string()),
    }
}

/// A model's tokenizer: text to token ids and back.
#[pyclass(frozen, module = "tenslib.tokenizer")]
struct Tokenizer {
    inner: tenstok::Tokenizer,
    /// What `open` was given, for `repr`.
    path: String,
}

#[pymethods]
impl Tokenizer {
    /// Opens a model's tokenizer: a GGUF file's, or a Hugging Face model directory's (`tokenizer.json` and the files
    /// beside it). `path` is the GGUF file, the directory, or the `tokenizer.json` in it.
    #[staticmethod]
    fn open(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let inner = py.detach(|| tenstok::Tokenizer::open(&path)).map_err(python_error)?;
        Ok(Tokenizer { inner, path: path.display().to_string() })
    }

    /// The token ids of `text`. With `add_special` the model's own special tokens go around it (a BOS before, if
    /// the model adds one). With `parse_special`, text that spells a special token (`<|im_end|>`) is that token;
    /// without, it is ordinary text, so that what a user typed cannot stand for a control token.
    #[pyo3(signature = (text, *, add_special = true, parse_special = false))]
    fn encode(&self, py: Python<'_>, text: &str, add_special: bool, parse_special: bool) -> PyResult<Vec<u32>> {
        py.detach(|| self.inner.encode(text, add_special, parse_special)).map_err(python_error)
    }

    /// The text of `ids`, with any bytes that are not UTF-8 (a character cut off at the end) replaced by U+FFFD.
    /// With `remove_special` a leading BOS and a trailing EOS that the model adds are left out; with
    /// `unparse_special` special tokens are given as their text (`<|im_end|>`), which otherwise they are not.
    #[pyo3(signature = (ids, *, remove_special = false, unparse_special = false))]
    fn decode(&self, py: Python<'_>, ids: Vec<u32>, remove_special: bool, unparse_special: bool) -> String {
        let bytes = py.detach(|| self.inner.decode(&ids, remove_special, unparse_special));
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// [`Tokenizer::decode`] as bytes, which may end inside a UTF-8 character.
    #[pyo3(signature = (ids, *, remove_special = false, unparse_special = false))]
    fn decode_bytes<'py>(
        &self,
        py: Python<'py>,
        ids: Vec<u32>,
        remove_special: bool,
        unparse_special: bool,
    ) -> Bound<'py, PyBytes> {
        let bytes = py.detach(|| self.inner.decode(&ids, remove_special, unparse_special));
        PyBytes::new(py, &bytes)
    }

    /// The bytes of one token on its own, a special token as its text.
    fn piece<'py>(&self, py: Python<'py>, id: u32) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.piece(id))
    }

    /// The id of the token whose stored text is exactly `text`, or None.
    fn token_id(&self, text: &str) -> Option<u32> {
        self.inner.token_id(text)
    }

    /// The stored text of the token `id`, or None for an id outside the vocabulary.
    fn token_text(&self, id: u32) -> Option<String> {
        self.inner.token_text(id).map(str::to_string)
    }

    /// A decoder for a reply generated a token at a time ([`StreamDecoder`]).
    fn stream(slf: Py<Self>) -> StreamDecoder {
        StreamDecoder { tokenizer: slf, inner: tenstok::StreamDecoder::new() }
    }

    /// The beginning-of-sequence token, or None.
    #[getter]
    fn bos(&self) -> Option<u32> {
        self.inner.bos()
    }

    /// The end-of-sequence token, or None.
    #[getter]
    fn eos(&self) -> Option<u32> {
        self.inner.eos()
    }

    /// The tokens that end a model's reply.
    #[getter]
    fn end_of_generation(&self) -> Vec<u32> {
        self.inner.end_of_generation().to_vec()
    }

    /// What the tokenizer's files hold that a user should know: a default taken, a part read another way than its
    /// own library reads it.
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.inner.warnings().iter().map(ToString::to_string).collect()
    }

    /// Where the tokenizer came from: "gguf" for a GGUF file, "huggingface" for a tokenizer.json.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            tenstok::Tokenizer::Gguf(_) => "gguf",
            tenstok::Tokenizer::Hf(_) => "huggingface",
        }
    }

    /// The number of tokens in the vocabulary.
    fn __len__(&self) -> usize {
        self.inner.n_vocab()
    }

    fn __repr__(&self) -> String {
        format!("Tokenizer.open({:?}) ({}, {} tokens)", self.path, self.kind(), self.inner.n_vocab())
    }
}

/// Turns the ids of a reply, given one at a time as they are generated, into text as it becomes final: a character
/// spread over several tokens comes out whole, and a space the next token may still take away is held back.
#[pyclass(module = "tenslib.tokenizer")]
struct StreamDecoder {
    tokenizer: Py<Tokenizer>,
    inner: tenstok::StreamDecoder,
}

#[pymethods]
impl StreamDecoder {
    /// Adds one generated token and returns the text that is now final (often empty).
    fn push(&mut self, py: Python<'_>, id: u32) -> String {
        let tokenizer = self.tokenizer.bind(py).get();
        self.inner.push(&tokenizer.inner, id)
    }

    /// Returns whatever is still held back, at the end of the reply.
    fn finish(&mut self, py: Python<'_>) -> String {
        let tokenizer = self.tokenizer.bind(py).get();
        self.inner.finish(&tokenizer.inner)
    }

    /// The tokens `ids` are given as their text though they are control tokens, which are otherwise left out.
    fn keep(&mut self, ids: Vec<u32>) {
        self.inner.keep(ids);
    }
}

/// The module `tenslib._native`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Tokenizer>()?;
    module.add_class::<StreamDecoder>()?;
    module.add("TokenizerError", module.py().get_type::<TokenizerError>())?;
    Ok(())
}
