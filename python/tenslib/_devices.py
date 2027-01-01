"""What a model can run on: ``devices``."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass

from tenslib import _native


@dataclass(frozen=True)
class Device:
    """A graphics card or the processor (``devices``). Printed, it is a line that says all of this."""

    id: str
    """What ``Model``'s ``device`` takes: ``"cuda:0"``, ``"metal"`` or ``"cpu"``."""
    name: str
    """What it is called: ``"NVIDIA GeForce RTX 5060 Ti"``."""
    memory: int | None
    """Its memory in bytes; None where the system doesn't say. The GPU of an Apple silicon Mac shares the Mac's."""
    free: int | None
    """How much of it is free now, in bytes, which changes as other programs run; None where the system doesn't say."""

    def __str__(self) -> str:
        says = f"{self.id}: {self.name}"
        if self.memory is not None:
            says += f", {self.memory / 1e9:.1f} GB"
        if self.free is not None:
            says += f" ({self.free / 1e9:.1f} GB free)"
        return says


def devices() -> list[Device]:
    """The graphics cards and the processor that models can run on here. The first is the one a model takes by itself; the
    processor is the last.

    >>> for device in tenslib.devices():
    ...     print(device)
    cuda:0: NVIDIA GeForce RTX 5060 Ti, 16.7 GB (16.5 GB free)
    cpu: Intel(R) Core(TM) i7-10700K CPU @ 3.80GHz, 67.2 GB (48.7 GB free)

    The first time takes a moment (two seconds on a Mac), as the card is got ready, which a model needs as well. Cards say a little less
    than is on the box. In a container with a limit on its memory, the processor's is that limit.

    A card that models can't use isn't listed: one from AMD or Intel, or one older than NVIDIA's RTX 20 series.
    """
    found = _native.devices()
    memory, free = _mac_memory() if sys.platform == "darwin" else (None, None)
    return [
        Device(id, name or _processor(), memory if total is None else total, free if left is None else left)
        for id, name, total, left in found
    ]


def _said(*command: str) -> str:
    """What a program of the system's prints, or nothing where it can't be run."""
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _mac_memory() -> tuple[int | None, int | None]:
    """A Mac's memory, and what of it programs can have: what is free, and what holds only what hasn't been used lately."""
    total = _said("/usr/sbin/sysctl", "-n", "hw.memsize")
    return int(total) if total.isdigit() else None, _free_pages(_said("/usr/bin/vm_stat"))


def _free_pages(said: str) -> int | None:
    """The bytes ``vm_stat`` says are free or inactive."""
    size = re.search(r"page size of (\d+) bytes", said)
    pages = re.findall(r"^Pages (?:free|inactive):\s+(\d+)", said, re.MULTILINE)
    return int(size[1]) * sum(map(int, pages)) if size and len(pages) == 2 else None


def _processor() -> str:
    """The processor's name where Rust doesn't know it: on a Mac and on Windows."""
    name = ""
    if sys.platform == "darwin":
        name = _said("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string")
    elif sys.platform == "win32":
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return name or "Processor"
