"""
Log messages
Multiprocessing does not support Python's logging module as concurrent
handling of log file writes is complex. Thus, we need our own logger. We use
a very simple approach without continuous logging to files.
"""

import inspect


def _format_message(msg, args):
    if not args:
        return str(msg)
    try:
        return str(msg) % args
    except Exception:
        parts = [str(msg)] + [str(arg) for arg in args]
        return " ".join(parts)

import alive_progress

NOTSET = 0
DEBUG = 10
INFO = 20
WARNING = 30
ERROR = 40
CRITICAL = 50

level = INFO


def basicConfig(new_level):
    global level
    level = new_level


def debug(msg, *args):
    if level > DEBUG:
        return
    msg = _format_message(msg, args)
    stack = inspect.stack()
    if len(stack) >= 1:
        parent_frame = stack[1][0]
        module_name = inspect.getmodule(parent_frame).__name__
    else:
        module_name = ""
    print(f"{module_name}: {msg}")


def info(msg, *args):
    if level > INFO:
        return
    print(_format_message(msg, args))


def warning(msg, *args):
    if level > WARNING:
        return
    print(_format_message(msg, args))


def error(msg, *args):
    if level > ERROR:
        return
    print(_format_message(msg, args))

def warning(msg):
    if level > WARNING:
        return
    print(f"WARNING: {msg}")

def error(msg):
    if level > ERROR:
        return
    print(f"ERROR: {msg}")


class NullBar:
    """A progress bar that displays nothing. It supports the parts of the
    alive_progress bar interface used in stgem: use as a context manager,
    bar(progress) and bar.text(message)."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __call__(self, *args, **kwargs):
        pass

    def text(self, *args, **kwargs):
        pass


def info_bar(*args, **kwargs):
    if level > INFO:
        # Display nothing when the logging level is above INFO.
        return NullBar()

    return alive_progress.alive_bar(*args, **kwargs)
