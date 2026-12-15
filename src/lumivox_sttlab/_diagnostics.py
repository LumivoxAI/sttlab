"""One best-effort diagnostic per model construction, never per inference."""

from time import perf_counter
from contextlib import suppress, contextmanager
from collections.abc import Iterator

from lumivox_core.logger import Logger


@contextmanager
def model_load(logger: Logger | None, model: str) -> Iterator[dict[str, str] | None]:
    if logger is None:
        yield None
        return

    fields: dict[str, str] = {}
    start = perf_counter()
    try:
        yield fields
    except Exception as error:
        if isinstance(error, OSError):
            category = "asset_io"
        elif isinstance(error, (ValueError, TypeError)):
            category = "validation"
        elif isinstance(error, ImportError):
            category = "dependency"
        else:
            category = "runtime"
        # Logger failures must not replace the original initialization error.
        with suppress(Exception):
            logger.error("model_load_failed", model=model, stage="initialization", category=category)
        raise
    with suppress(Exception):
        logger.info("model_loaded", model=model, duration_ms=(perf_counter() - start) * 1000, **fields)
