"""Writes THIRD-PARTY-LICENSES.txt: the licences of the Rust crates compiled into this package's wheels.

    python tools/third_party.py            write the file
    python tools/third_party.py --check    fail if the file is not what would be written (make check runs this)

A wheel holds one compiled module, and in it the code of every crate this one depends on: tenslib, tensserve, the
libraries under them, PyO3 and the crates those use. Their licences (MIT, Apache-2.0, ISC, the BSD licences, Zlib,
Unicode's, and CDLA-Permissive-2.0 for the web's root certificates that the downloads check against: all of which let
the code and data be passed on) ask that their notices go with copies, compiled ones included, so the wheels and the source archive carry
this file (pyproject.toml, license-files).

Which crates: those `cargo metadata` reaches from this one through normal dependencies, for any platform and with
every feature (Apple silicon's wheel is built with `metal`, the others with `cuda` or neither). Build
dependencies and procedural macros are left out, since they run while compiling and leave no code in the module. Of a
crate under a choice of licences the MIT text is taken where it has one (it names the copyright holders, and is
short), and a NOTICE file is added where a crate has one (tenstok's, for llama.cpp's tables and Unicode's data).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "THIRD-PARTY-LICENSES.txt"
# The licence file of a crate, most wanted first.
NAMES = ["LICENSE-MIT", "LICENSE-MIT.md", "LICENSE-MIT.txt", "LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"]
NOTICES = ["NOTICE", "NOTICE.md", "NOTICE.txt"]
# Crates published without a licence file, whose repository holds the one that applies: its text, by repository.
# Any other crate without one stops the script, so that nothing goes out unlicensed by mistake.
REPOSITORY_LICENCES = {
    # objc2's LICENSE-MIT.txt, for block2 and the objc2 crates of the Apple GPU wheel (each MIT, or MIT among others; from its main
    # branch, 2026-12-19).
    "https://github.com/madsmtm/objc2": """Copyright 2026 Mads Marquart

Permission is hereby granted, free of charge, to any
person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the
Software without restriction, including without
limitation the rights to use, copy, modify, merge,
publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software
is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice
shall be included in all copies or substantial portions
of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF
ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A
PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT
SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
DEALINGS IN THE SOFTWARE.""",
    # windows-rs's license-mit (the crates are MIT OR Apache-2.0; the MIT text is the one taken, as elsewhere here).
    "https://github.com/microsoft/windows-rs": """MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.""",
}


def linked_crates() -> list[dict]:
    """The packages whose code is in the compiled module, but for this one, by name and version."""
    meta = json.loads(
        subprocess.run(
            ["cargo", "metadata", "--format-version", "1", "--locked", "--all-features"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        ).stdout
    )
    packages = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    root = meta["resolve"]["root"]
    seen: set[str] = set()
    todo = [root]
    while todo:
        package = todo.pop()
        if package in seen:
            continue
        seen.add(package)
        for dep in nodes[package]["deps"]:
            normal = any(kind["kind"] is None for kind in dep["dep_kinds"])
            macro = any("proc-macro" in target["kind"] for target in packages[dep["pkg"]]["targets"])
            if normal and not macro:
                todo.append(dep["pkg"])
    seen.discard(root)
    return sorted((packages[p] for p in seen), key=lambda p: (p["name"], p["version"]))


def named(directory: Path, name: str) -> Path | None:
    """The file of `directory` called `name`, whatever the case of its letters (windows-rs's crates carry
    `license-mit`): read from the directory's listing, so that Linux, whose file names keep case, and macOS and
    Windows, whose do not, find the same file."""
    files = {f.lower(): f for f in sorted(os.listdir(directory)) if (directory / f).is_file()}
    found = files.get(name.lower())
    return directory / found if found else None


def text() -> str:
    parts = [
        "The licences of the Rust crates compiled into tenslib's wheels (the Python package `tenslib`, from the\n"
        "repository tenslib-python). The package itself is under the MIT licence or the Apache License 2.0, at your\n"
        "option (LICENSE-MIT, LICENSE-APACHE). The Rust standard library, compiled in as well, is under the MIT\n"
        "licence or the Apache License 2.0 (https://www.rust-lang.org/policies/licenses). Written by\n"
        "tools/third_party.py.\n"
    ]
    for package in linked_crates():
        directory = Path(package["manifest_path"]).parent
        licence = next((f for f in (named(directory, n) for n in NAMES) if f is not None), None)
        if licence is not None:
            licence_text = licence.read_text(encoding="utf-8").strip()
        elif package.get("repository") in REPOSITORY_LICENCES:
            licence_text = (f"(the licence file of {package['repository']}, which this crate's package does not "
                            f"carry)\n\n{REPOSITORY_LICENCES[package['repository']]}")
        else:
            raise SystemExit(f"{package['name']} {package['version']} has no licence file in {directory}")
        rule = "=" * 100
        head = f"{rule}\n{package['name']} {package['version']}\nlicence: {package['license']}"
        if package.get("repository"):
            head += f"\n{package['repository']}"
        parts.append(f"{head}\n{rule}\n\n{licence_text}\n")
        for name in NOTICES:
            if (file := named(directory, name)) is not None:
                notice = file.read_text(encoding="utf-8").strip()
                parts.append(f"{'-' * 100}\n{package['name']}'s {name}\n{'-' * 100}\n\n{notice}\n")
    return "\n".join(parts)


def main() -> None:
    wanted = text()
    if sys.argv[1:] == ["--check"]:
        if not OUT.is_file() or OUT.read_text(encoding="utf-8") != wanted:
            raise SystemExit(f"{OUT.name} is not what tools/third_party.py writes: run it, and commit the file")
        return
    OUT.write_text(wanted, encoding="utf-8")
    print(f"wrote {OUT.name}: {wanted.count('=' * 100) // 2} crates")


if __name__ == "__main__":
    main()
