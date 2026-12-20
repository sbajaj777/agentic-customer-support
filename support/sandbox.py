"""Process-local visitor sandboxes for the hosted synthetic demo."""

import os
import sqlite3
import time
from contextlib import contextmanager
from secrets import token_hex
from threading import Lock

from support.db import MEMORY_STORE

_lock = Lock()
_template = None
_visitors = {}


@contextmanager
def use_store(uri):
    context = MEMORY_STORE.set(uri)
    try:
        yield
    finally:
        MEMORY_STORE.reset(context)


def _prune(now):
    expired = [token for token, (_, _, deadline, _) in _visitors.items() if deadline <= now]
    for token in expired:
        _, anchor, _, _ = _visitors.pop(token)
        anchor.close()


def start(customer):
    from scripts.seed import seed
    from support.agent import start as start_session

    global _template
    with _lock:
        now = time.monotonic()
        _prune(now)
        if len(_visitors) >= int(os.getenv("SUPPORT_MAX_VISITORS", "32")):
            raise OverflowError("The demo has reached its visitor limit. Try again later.")
        if _template is None:
            template_uri = f"file:template-{token_hex(16)}?mode=memory&cache=shared"
            template = sqlite3.connect(template_uri, uri=True, check_same_thread=False)
            try:
                with use_store(template_uri):
                    seed()
            except BaseException:
                template.close()
                raise
            _template = template
        uri = f"file:visitor-{token_hex(16)}?mode=memory&cache=shared"
        anchor = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            _template.backup(anchor)
            with use_store(uri):
                token = start_session(customer)
        except BaseException:
            anchor.close()
            raise
        _visitors[token] = (uri, anchor, now + int(os.getenv("SUPPORT_VISITOR_TTL", "1800")), Lock())
        return token


@contextmanager
def visitor(token):
    with _lock:
        _prune(time.monotonic())
        record = _visitors.get(token)
        if record is None:
            raise LookupError("Invalid or expired demo session")
        uri = record[0]
        # Hold the database open if the session expires during a request.
        lease = sqlite3.connect(uri, uri=True)
    try:
        with record[3], use_store(uri):
            yield token
    finally:
        lease.close()
