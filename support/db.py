import os
import sqlite3
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("SUPPORT_DATA", ROOT / "data"))
TODAY = "2026-06-01"
MEMORY_STORE = ContextVar("memory_store", default=None)
SCHEMA = """
CREATE TABLE IF NOT EXISTS customers(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS products(id INTEGER PRIMARY KEY, name TEXT, category TEXT, cents INTEGER, warranty INTEGER, specs TEXT);
CREATE TABLE IF NOT EXISTS orders(id INTEGER PRIMARY KEY, customer INTEGER REFERENCES customers(id), placed TEXT, status TEXT, address TEXT);
CREATE INDEX IF NOT EXISTS customer_orders ON orders(customer, placed DESC, id DESC);
CREATE TABLE IF NOT EXISTS items(order_id INTEGER REFERENCES orders(id), product INTEGER REFERENCES products(id), quantity INTEGER, cents INTEGER, PRIMARY KEY(order_id,product));
CREATE TABLE IF NOT EXISTS payments(order_id INTEGER PRIMARY KEY REFERENCES orders(id), method TEXT, status TEXT, cents INTEGER);
CREATE TABLE IF NOT EXISTS shipments(order_id INTEGER PRIMARY KEY REFERENCES orders(id), expected TEXT, delivered TEXT, tracking TEXT);
CREATE TABLE IF NOT EXISTS refunds(id INTEGER PRIMARY KEY, order_id INTEGER UNIQUE REFERENCES orders(id), cents INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS tickets(id INTEGER PRIMARY KEY, customer INTEGER REFERENCES customers(id), order_id INTEGER REFERENCES orders(id), category TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, customer INTEGER REFERENCES customers(id), history TEXT DEFAULT '[]', last_order INTEGER, pending TEXT);
CREATE TABLE IF NOT EXISTS audit(id TEXT PRIMARY KEY, session TEXT REFERENCES sessions(token), decision TEXT, result TEXT, at TEXT DEFAULT CURRENT_TIMESTAMP);
"""


@contextmanager
def connect(mutate=False):
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "store.sqlite"
    memory = MEMORY_STORE.get()
    if memory:
        db = sqlite3.connect(memory, uri=True, timeout=10)
        close = db.close
    else:
        from sqlalchemy import create_engine
        engine = create_engine("sqlite://", creator=lambda: sqlite3.connect(path, timeout=10))
        wrapper = engine.raw_connection()
        db = wrapper.driver_connection

        def close():
            wrapper.close()
            engine.dispose()

    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    try:
        if mutate:
            db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        close()


def init():
    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)


def rows(db, sql, *args):
    return [dict(row) for row in db.execute(sql, args)]


def one(db, sql, *args):
    return next(iter(rows(db, sql, *args)), None)

