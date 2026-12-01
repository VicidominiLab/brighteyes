import contextlib
import io
import warnings
from collections.abc import Callable
from typing import Any

CPU_FALLBACK = "sum_channel_applying_shifts backend='auto' requested GPU"

ERRORS = (
    ArithmeticError,
    ImportError,
    LookupError,
    NotImplementedError,
    OSError,
    TypeError,
    ValueError,
)


def error(call: Callable[..., Any]) -> str:
    """Return the name of the exception `call` raises, and fail when it raises none."""
    try:
        call()
    except ERRORS as exc:
        return type(exc).__name__
    raise AssertionError("no exception raised")


def warned(call: Callable[..., Any]) -> tuple[Any, list[tuple[str, str]]]:
    """Return the result of `call` with the category and text of each warning it issued.

    The text has the old module name of the MCS reader replaced by the name
    of the package that now reads the file, because the move rewrote it
    inside a warning message. The warning
    the old channel sum gave when it fell back to the CPU is left out,
    because the device choice now falls back without one.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = call()
    return result, [
        (
            item.category.__name__,
            str(item.message).replace(
                "brighteyes_mcs_reader.reader_legacy", "brighteyes.io"
            ),
        )
        for item in record
        if not str(item.message).startswith(CPU_FALLBACK)
    ]


def printed(call: Callable[..., Any]) -> tuple[Any, str]:
    """Return the result of `call` with the text it printed."""
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        result = call()
    return result, stdout.getvalue()
