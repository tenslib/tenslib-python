"""The errors tenslib raises.

- ``TenslibError``: a model that cannot be opened or run, a download that failed.
- ``RequestError`` (a ``TenslibError`` and a ``ValueError``): a request the model refused, with OpenAI's error fields:
  ``status`` (the HTTP status a server would give), ``type``, ``param`` and ``code``.

A file that cannot be read is an ``OSError`` (a missing one ``FileNotFoundError``), as Python's own calls raise.
"""


class TenslibError(Exception):
    """A model that cannot be opened or run, or a download that failed."""


class RequestError(TenslibError, ValueError):
    """A request the model refused, as OpenAI's API would refuse it: ``status``, ``type``, ``param``, ``code``."""

    status: int = 400
    type: str | None = None
    param: str | None = None
    code: str | None = None


__all__ = ["TenslibError", "RequestError"]
