"""Error taxonomy.

The single most important distinction for retries: is the failure *permanent*
(bad input: retrying will fail the same way) or *transient* (OOM, a crashed
worker, a model download hiccup: retrying may succeed)? Anything that is not a
PermanentError is treated as transient by the job runner.
"""


class PermanentError(Exception):
    """The request itself is bad. Do not retry; report to the client."""


class UnsupportedLanguageError(PermanentError):
    pass


class EngineUnavailableError(RuntimeError):
    """The engine's optional dependency or model is not installed (a deployment problem)."""
