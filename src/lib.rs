//! # tenslib._native: the Rust half of the Python package
//!
//! The compiled module that the Python package `tenslib` (in `python/tenslib/`) imports. It wraps the Rust library
//! tenslib: language models run in this process, and their tokenizers.
//!
//! ```text
//!   Python caller
//!     |  tenslib.Model("model.gguf").chat(messages=[...])      tenslib.tokenizer.Tokenizer.open("model.gguf")
//!     v
//!   python/tenslib/                 the names Python code imports; requests and replies as dicts and objects
//!     v
//!   this module                     model.rs: models, through tensserve's engine (the path `tensrun serve`
//!                                   takes); server.rs: tensserve's HTTP server over one of
//!                                   them; tokenizer.rs: tenstok's tokenizers; devices.rs: what
//!                                   a model can run on. The GIL is let go of while
//!                                   either works.
//!     v
//!   tenslib, tensserve, tenstok
//! ```

use pyo3::prelude::*;

mod devices;
mod model;
mod server;
mod tokenizer;

/// The module `tenslib._native`.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<tokenizer::Tokenizer>()?;
    module.add_class::<tokenizer::StreamDecoder>()?;
    module.add("TokenizerError", module.py().get_type::<tokenizer::TokenizerError>())?;
    module.add_class::<model::Model>()?;
    module.add_class::<model::ChatStream>()?;
    module.add_class::<server::Server>()?;
    module.add_function(wrap_pyfunction!(devices::devices, module)?)?;
    module.add_function(wrap_pyfunction!(model::pull, module)?)?;
    module.add_function(wrap_pyfunction!(model::set_errors, module)?)?;
    Ok(())
}
