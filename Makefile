# Checks to run before every commit. `make check` runs them all, and any warning counts as an error.
#
#   fmt      the Rust code is formatted with rustfmt
#   ascii    comments and Markdown hold ASCII characters only (COMMENTING.md)
#   clippy   clippy and the crate's lints (see [lints] in Cargo.toml) pass
#   test     the package is built (optimised, into the virtual environment .venv) and its tests pass, and
#            THIRD-PARTY-LICENSES.txt is what tools/third_party.py writes for the crates the lock names
#
# The test that compares with Hugging Face's tokenizers library runs when that is installed (it is in .venv).
#
# `make venv` makes .venv (Python 3.10 or later, with maturin, pytest and tokenizers) if it is not there;
# `make test` does it when needed.

.PHONY: check fmt ascii clippy test develop venv

PYTHON ?= python3
VENV = .venv

check: fmt ascii clippy test

fmt:
	cargo fmt --all -- --check

# A non-ASCII byte after a comment marker on a line of source, or anywhere in a Markdown file, is refused: the lines
# are printed. String literals and data files are not looked at (COMMENTING.md, "ASCII only").
ascii:
	@! git ls-files '*.rs' | LC_ALL=C xargs grep -n '//.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.py' '*.pyi' '*.sh' '*.yml' '*.toml' Makefile | LC_ALL=C xargs grep -n '#.*[^[:print:][:space:]]' /dev/null
	@! git ls-files '*.md' | LC_ALL=C xargs grep -n '[^[:print:][:space:]]' /dev/null

clippy:
	cargo clippy --all-targets -- -D warnings

$(VENV)/bin/maturin:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --quiet maturin pytest numpy "tokenizers<1"

venv: $(VENV)/bin/maturin

develop: venv
	VIRTUAL_ENV=$(CURDIR)/$(VENV) $(VENV)/bin/maturin develop --release --quiet

test: develop
	$(VENV)/bin/python tools/third_party.py --check
	$(VENV)/bin/pytest -q -rs
