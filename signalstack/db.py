"""Data-access layer for two databases with one set of SQL.

* SQLite (default)  - one file, nothing to install; used on a laptop and in Docker.
* Postgres          - set DATABASE_URL (for example a free Neon database); used online so data survives restarts.

The application writes plain SQL with ``?`` placeholders. The few differences between the two are handled in ``_pg()``.
"""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from . import config

log = logging.getLogger("signalstack.db")
_local = threading.local()
_init_lock = threading.Lock()
_initialised = False
POSTGRES = config.DATABASE_URL.startswith(("postgres://", "postgresql://"))
_NO_ID = {"profiles", "settings", "llm_cache"}  # tables whose primary key is not called id

# Columns added after the first release: (table, column, type). Old databases get them on start-up.
_NEW_COLUMNS = [("items", "subject", "TEXT"), ("items", "subject_name", "TEXT"), ("items", "personal", "REAL"),
                ("companies", "owner", "TEXT")]


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ago(days: float) -> str:
    """The moment ``days`` days ago, in the same text format as now(), so the two can be compared in SQL."""
    return (datetime.now(timezone.utc) - timedelta(days=days)).replace(microsecond=0).isoformat()


# --------------------------------------------------------------------------- connections
def conn():
    c = getattr(_local, "conn", None)
    if c is not None and not (POSTGRES and c.closed):
        return c
    if POSTGRES:
        import psycopg
        from psycopg.rows import dict_row
        # prepare_threshold=None: prepared statements do not survive a connection pooler (Neon, Supabase).
        c = psycopg.connect(config.DATABASE_URL, autocommit=True, row_factory=dict_row, prepare_threshold=None, connect_timeout=15)
    else:
        c = sqlite3.connect(config.DB_PATH, timeout=30, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
    _local.conn = c
    return c


@lru_cache(maxsize=1000)
def _pg(sql: str) -> str:
    sql = sql.replace("%", "%%").replace("?", "%s")
    sql = re.sub(r"\bLIKE\b", "ILIKE", sql)                               # SQLite's LIKE ignores case
    return re.sub(r"\bDESC\b(?!\s+NULLS)", "DESC NULLS LAST", sql)        # SQLite puts empty values last


def _value(v: Any) -> Any:
    if isinstance(v, (dict, list)):
        v = json.dumps(v, ensure_ascii=False)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, str):
        return v.replace("\x00", "") if "\x00" in v else v
    return v.item() if hasattr(v, "item") else v  # numpy number -> Python number


def _run(sql: str, params: Iterable[Any]):
    vals = tuple(_value(p) for p in params)
    if not POSTGRES:
        return conn().execute(sql, vals)
    import psycopg
    try:
        return conn().execute(_pg(sql), vals)
    except (psycopg.OperationalError, psycopg.InterfaceError):  # an idle online database closes connections: reconnect once
        _local.conn = None
        return conn().execute(_pg(sql), vals)


# --------------------------------------------------------------------------- queries
def q(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    return [dict(r) for r in _run(sql, params).fetchall()]


def one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    r = _run(sql, params).fetchone()
    return dict(r) if r else None


def scalar(sql: str, params: Iterable[Any] = ()) -> Any:
    r = _run(sql, params).fetchone()
    return next(iter(dict(r).values())) if r else None


def execute(sql: str, params: Iterable[Any] = ()) -> int:
    """Run a statement and return how many rows it changed."""
    cur = _run(sql, params)
    if not POSTGRES:
        conn().commit()
    return cur.rowcount


def insert(table: str, row: dict) -> int | None:
    sql = f"INSERT INTO {table} ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})"
    if POSTGRES:
        if table in _NO_ID:
            _run(sql, row.values())
            return None
        return _run(sql + " RETURNING id", row.values()).fetchone()["id"]
    cur = _run(sql, row.values())
    conn().commit()
    return cur.lastrowid


def update(table: str, row_id: int, fields: dict, key: str = "id") -> None:
    if fields:
        execute(f"UPDATE {table} SET {', '.join(f'{k}=?' for k in fields)} WHERE {key}=?", [*fields.values(), row_id])


def update_many(table: str, rows: list[tuple[int, dict]]) -> None:
    """Update many rows that share the same columns in one go (much faster than one commit per row)."""
    if not rows:
        return
    cols = list(rows[0][1])
    sql = f"UPDATE {table} SET {', '.join(f'{k}=?' for k in cols)} WHERE id=?"
    vals = [[_value(f[c]) for c in cols] + [i] for i, f in rows]
    if POSTGRES:
        with conn().transaction(), conn().cursor() as cur:
            cur.executemany(_pg(sql), vals)
    else:
        conn().executemany(sql, vals)
        conn().commit()


def loads(v: str | None, default: Any = None) -> Any:
    if not v:
        return default
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------- start-up
def _tables(schema: str) -> list[str]:
    return re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", schema)


def _schema_for_postgres(schema: str) -> list[str]:
    schema = re.sub(r"--[^\n]*", "", schema)
    schema = re.sub(r"PRAGMA[^;]*;", "", schema)
    schema = schema.replace("INTEGER PRIMARY KEY AUTOINCREMENT", "INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY")
    schema = re.sub(r"\bREAL\b", "DOUBLE PRECISION", schema)
    return [s.strip() for s in schema.split(";") if s.strip()]


def init_db() -> None:
    global _initialised
    with _init_lock:
        if _initialised:
            return
        schema = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
        if POSTGRES:
            c = conn()
            with c.transaction():
                c.execute("SELECT pg_advisory_xact_lock(727274)")  # two servers starting at once must not both create tables
                for stmt in _schema_for_postgres(schema):
                    c.execute(stmt)
                for t, col, typ in _NEW_COLUMNS:
                    c.execute(f"ALTER TABLE {t} ADD COLUMN IF NOT EXISTS {col} {typ.replace('REAL', 'DOUBLE PRECISION')}")
                if config.SEED_DB.exists() and not c.execute("SELECT 1 FROM companies LIMIT 1").fetchone():
                    copy_from_sqlite(config.SEED_DB, _tables(schema))
        else:
            c = conn()
            c.executescript(schema)
            for t, col, typ in _NEW_COLUMNS:
                if col not in {r["name"] for r in c.execute(f"PRAGMA table_info({t})")}:
                    c.execute(f"ALTER TABLE {t} ADD COLUMN {col} {typ}")
            c.commit()
        _initialised = True


def copy_from_sqlite(path: Path, tables: list[str]) -> dict[str, int]:
    """Copy every row of a SQLite file into the (empty) Postgres database, keeping the ids."""
    src = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    have = {r[0] for r in src.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    copied = {}
    c = conn()
    for t in tables:
        if t not in have:
            continue
        rows = src.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()
        if not rows:
            continue
        cols = rows[0].keys()
        later = [k for k in ("dup_of", "duplicate_of", "parent_id") if k in cols]  # may point at a row that comes later
        sql = _pg(f"INSERT INTO {t} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)}) ON CONFLICT DO NOTHING")
        with c.cursor() as cur:
            cur.executemany(sql, [[None if k in later else _value(r[k]) for k in cols] for r in rows])
            for k in later:
                pairs = [(r[k], r["id"]) for r in rows if r[k] is not None]
                if pairs:
                    cur.executemany(f"UPDATE {t} SET {k}=%s WHERE id=%s", pairs)
            if "id" in cols:
                cur.execute(f"SELECT setval(pg_get_serial_sequence('{t}', 'id'), (SELECT MAX(id) FROM {t}))")
        copied[t] = len(rows)
    src.close()
    log.info("copied demo data: %s", copied)
    return copied
