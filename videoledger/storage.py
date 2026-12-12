"""Recover local evaluation results when a shared filesystem is temporarily unavailable."""

import errno
import json
import logging
import os
import time
from functools import wraps
from uuid import uuid4

TRANSIENT = {errno.ENOTCONN, errno.EIO, errno.ESTALE, errno.ETIMEDOUT, errno.EAGAIN}
logger = logging.getLogger(__name__)


def raise_if_transient(exc):
    """Let a storage retry handle an outage before a tool converts it to a result."""
    if isinstance(exc, OSError) and exc.errno in TRANSIENT:
        raise exc


def retry_storage(operation):
    """Retry only filesystem operations, reopening their files on each attempt."""
    @wraps(operation)
    def run(*args, **kwargs):
        delay = 1
        while True:
            try:
                return operation(*args, **kwargs)
            except OSError as exc:
                if exc.errno not in TRANSIENT:
                    raise
                logger.warning("Retrying storage I/O after %ss (%s)", delay, errno.errorcode[exc.errno])
                time.sleep(delay)
                delay = min(30, 2 * delay)
    return run


def append_jsonl(path, record):
    import fcntl

    data = json.dumps(record, ensure_ascii=False).encode("utf-8")
    attempted = False

    @retry_storage
    def append():
        nonlocal attempted
        with path.open("a+b") as file:
            fcntl.flock(file, fcntl.LOCK_EX)
            file.seek(0, os.SEEK_END)
            if file.tell():
                file.seek(-1, os.SEEK_END)
                if file.read(1) != b"\n":
                    file.write(b"\n")  # Separate an incomplete tail left by an interrupted writer.
            if attempted:
                # The server may have committed the record before fsync reported an error.
                file.seek(0)
                if any(line.rstrip(b"\n") == data for line in file):
                    os.fsync(file.fileno())
                    return
            attempted = True
            file.write(data + b"\n")
            file.flush()
            os.fsync(file.fileno())
    append()


def write_text(path, content):
    """Atomically publish text that has already been computed."""
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")

    @retry_storage
    def publish():
        with temp.open("w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        temp.replace(path)

    try:
        publish()
    finally:
        retry_storage(temp.unlink)(missing_ok=True)
