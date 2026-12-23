"""Content-addressed AST cache and safe serialization codecs.

This module owns persistence for parsed facts. It does not know about Git
snapshots or analysis orchestration.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import zlib
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from hamlets.core.facts import (
    INDEX_SCHEMA_VERSION,
    AliasFact,
    BaseRef,
    BodyFacts,
    CallFact,
    CallSite,
    ClassAttrDecl,
    ClassDecl,
    DeclSkeleton,
    DispatchBinding,
    DynamicFact,
    FuncDecl,
    GuardFact,
    GuardFrame,
    ImportFact,
    LocalTypeHint,
    MethodDecl,
    MethodRebind,
    ParamSpec,
    ScopeBodyFacts,
    SelfAttrWriteFact,
    SubmoduleBind,
    SuperCallFact,
    TopBindingFact,
    ValueRefFact,
)

_TOKENS_MAGIC = "HTOK1:"
_SQLITE_TIMEOUT_SECONDS = 3.0
_MAX_CONSECUTIVE_LOCK_RETRIES = 2


def _close_quietly(conn: sqlite3.Connection | None) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except sqlite3.Error:
        pass


def _is_transient_lock_error(exc: sqlite3.OperationalError) -> bool:
    code = getattr(exc, "sqlite_errorcode", None)
    if isinstance(code, int):
        primary = code & 0xFF
        busy = getattr(sqlite3, "SQLITE_BUSY", 5)
        locked = getattr(sqlite3, "SQLITE_LOCKED", 6)
        return primary in (busy, locked)
    return False


def _json_default(o: Any) -> Any:
    if isinstance(o, CallSite):
        return (o.line, o.col_offset, o.callee, o.args, o.keywords)
    if isinstance(o, GuardFrame):
        return (o.kind, o.expr, o.lineno)
    raise TypeError(f"Unsupported cache serialization type: {type(o).__name__}")


def _dec_decl(r: Any) -> DeclSkeleton:
    if not isinstance(r, list) or len(r) != 8:
        raise ValueError("Malformed cached DeclSkeleton")
    _mk_imp = ImportFact._make
    _mk_alias = AliasFact._make
    _mk_ps = ParamSpec._make
    _mk_base = BaseRef._make
    # JSON encodes the entire NamedTuple positionally; _make enforces the same
    # arity, including annotation metadata, under INDEX_SCHEMA_VERSION.
    _mk_cattr = ClassAttrDecl._make
    _mk_sub = SubmoduleBind._make
    _mk_reb = MethodRebind._make
    _tuple = tuple
    _map = map
    return DeclSkeleton(
        r[0],
        _tuple(_map(_mk_imp, r[1])),
        r[2],
        _tuple(r[3]) if r[3] is not None else None,
        _tuple(_map(_mk_alias, r[4])),
        _tuple(
            [TopBindingFact(x[0], x[1], _tuple(x[2]), x[3], x[4], x[5]) for x in r[5]]
        ),
        _tuple(
            [
                FuncDecl(
                    x[0],
                    x[1],
                    x[2],
                    x[3],
                    _tuple(x[4]),
                    _tuple(_map(_tuple, x[5])),
                    _tuple(_map(_tuple, x[6])),
                    x[7],
                    x[8],
                    _tuple(_map(_tuple, x[9])),
                    _tuple(_map(_mk_ps, x[10])),
                )
                for x in r[6]
            ]
        ),
        _tuple(
            [
                ClassDecl(
                    x[0],
                    x[1],
                    x[2],
                    x[3],
                    _tuple(_map(_mk_base, x[4])),
                    _tuple(
                        [
                            MethodDecl(
                                m[0],
                                m[1],
                                m[2],
                                m[3],
                                m[4],
                                _tuple(m[5]),
                                _tuple(_map(_tuple, m[6])),
                                _tuple(_map(_tuple, m[7])),
                                m[8],
                                m[9],
                                m[10],
                                m[11],
                                _tuple(_map(_tuple, m[12])),
                                _tuple(_map(_mk_ps, m[13])),
                            )
                            for m in x[5]
                        ]
                    ),
                    _tuple(_map(_mk_cattr, x[6])),
                    _tuple(_map(_mk_sub, x[7])),
                    _tuple(_map(_mk_reb, x[8])),
                    x[9],
                    _tuple(x[10]),
                    _tuple(_map(_tuple, x[11])),
                )
                for x in r[7]
            ]
        ),
    )


def _dec_body(r: Any) -> BodyFacts:
    if not isinstance(r, list) or len(r) != 3:
        raise ValueError("Malformed cached BodyFacts")
    _mk_imp = ImportFact._make
    _mk_lt = LocalTypeHint._make
    _mk_vr = ValueRefFact._make
    _mk_de = DynamicFact._make
    _mk_db = DispatchBinding._make
    _cs = CallSite
    _gf = GuardFrame
    _cf = CallFact
    _sc = SuperCallFact
    _gfact = GuardFact
    _sw = SelfAttrWriteFact
    _scope = ScopeBodyFacts
    _tuple = tuple
    _map = map
    scopes = [
        _scope(
            s[0],
            s[1],
            s[2],
            s[3],
            _tuple(_map(_mk_imp, s[4])) if s[4] else (),
            _tuple(_map(_mk_lt, s[5])) if s[5] else (),
            _tuple([_sc(sc[0], sc[1], _tuple(sc[2]), sc[3]) for sc in s[6]])
            if s[6]
            else (),
            _tuple(
                [
                    _cf(
                        c[0],
                        c[1],
                        c[2],
                        c[3],
                        _tuple(c[4]),
                        _tuple(c[5]),
                        c[6],
                        _cs(
                            c[7][0],
                            c[7][1],
                            c[7][2],
                            _tuple(c[7][3]),
                            _tuple(_map(_tuple, c[7][4])),
                        ),
                        _tuple(c[8]),
                        c[9],
                        _tuple([_gf(gf[0], gf[1], gf[2]) for gf in c[10]])
                        if c[10]
                        else (),
                    )
                    for c in s[7]
                ]
            )
            if s[7]
            else (),
            _tuple(_map(_mk_vr, s[8])) if s[8] else (),
            _tuple(s[9]) if s[9] else (),
            _tuple(_map(_mk_de, s[10])) if s[10] else (),
            _tuple(
                [
                    _gfact(
                        g[0], g[1], g[2], g[3], _tuple(g[4]), _tuple(g[5]), _tuple(g[6])
                    )
                    for g in s[11]
                ]
            )
            if s[11]
            else (),
            _tuple(
                [
                    _sw(
                        w[0],
                        w[1],
                        _tuple(w[2]),
                        w[3],
                        _tuple(w[4]),
                        _tuple([_gf(gf[0], gf[1], gf[2]) for gf in w[5]])
                        if w[5]
                        else (),
                        w[6],
                    )
                    for w in s[12]
                ]
            )
            if s[12]
            else (),
            _tuple(_map(_tuple, s[13])) if s[13] else (),
            _tuple(s[14]) if s[14] else (),
        )
        for s in r[1]
    ]
    return BodyFacts(
        r[0],
        _tuple(scopes),
        _tuple(_map(_mk_db, r[2])) if r[2] else (),
    )


# Invalidate pre-end-position v0.1.7 blobs, even when a file had no submodules.
_FACT_CODEC = "end-pos-v2"


def _dump_blob(obj: DeclSkeleton | BodyFacts) -> bytes:
    if not isinstance(obj, (DeclSkeleton, BodyFacts)):
        raise TypeError(f"Unsupported cache serialization type: {type(obj).__name__}")
    payload = json.dumps(
        (_FACT_CODEC, obj),
        separators=(",", ":"),
        ensure_ascii=True,
        default=_json_default,
    ).encode("ascii")
    return zlib.compress(payload, level=1)


def _load_fact_blob(data: bytes) -> Any:
    codec, payload = json.loads(zlib.decompress(data).decode("ascii"))
    if codec != _FACT_CODEC:
        raise ValueError("Incompatible cached fact encoding")
    return payload


def _load_decl_blob(data: bytes) -> DeclSkeleton:
    return _dec_decl(_load_fact_blob(data))


def _load_body_blob(data: bytes) -> BodyFacts:
    return _dec_body(_load_fact_blob(data))


def _dump_tokens(tokens: frozenset[str]) -> bytes:
    ordered = sorted(tokens)
    payload = f"{_TOKENS_MAGIC}{len(ordered)}\n" + "\n".join(ordered)
    return zlib.compress(payload.encode("utf-8"), level=1)


def _load_tokens(data: bytes) -> frozenset[str]:
    raw = zlib.decompress(data).decode("utf-8")
    if not raw.startswith(_TOKENS_MAGIC):
        raise ValueError("Malformed cached token set: missing header")
    nl = raw.find("\n")
    if nl == -1:
        raise ValueError("Malformed cached token set: missing newline")
    expected_count = int(raw[len(_TOKENS_MAGIC) : nl])
    if expected_count < 0:
        raise ValueError("Malformed cached token set: negative count")
    body = raw[nl + 1 :]
    if expected_count == 0:
        if body != "":
            raise ValueError("Malformed cached token set: unexpected body")
        return frozenset()
    parts = body.split("\n")
    if len(parts) != expected_count or "" in parts:
        raise ValueError("Malformed cached token set: count mismatch")
    return frozenset(parts)


def default_cache_path(cache_dir: Path | None = None) -> Path:
    if cache_dir is not None:
        return cache_dir / "ast_cache_v2.sqlite"
    base = os.environ.get("HAMLETS_CACHE_DIR")
    if base:
        root = Path(base)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg) / "hamlets" if xdg else Path.home() / ".cache" / "hamlets"
    return root / "ast_cache_v2.sqlite"


def git_blob_sha1(data: bytes) -> str:
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()


class BlobAstCache:
    """Two-table SQLite cache separating lightweight DeclSkeleton + token index from heavy BodyFacts.

    Gracefully falls back to immutable read-only SQLite (or in-memory) inside read-only sandboxes.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or default_cache_path()
        self.read_only = False
        self._lock_degraded = False
        self._consecutive_busy_errors = 0
        self._wrote = False
        self._closed = False
        self._mem_decls: dict[str, tuple[DeclSkeleton, frozenset[str]]] = {}
        self._mem_bodies: dict[str, BodyFacts] = {}
        conn: sqlite3.Connection | None = None
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=_SQLITE_TIMEOUT_SECONDS)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS decl_blobs (
                    schema_ver TEXT NOT NULL,
                    blob_sha TEXT NOT NULL,
                    decl_blob BLOB NOT NULL,
                    tokens_blob BLOB NOT NULL,
                    PRIMARY KEY (schema_ver, blob_sha)
                );
                CREATE TABLE IF NOT EXISTS body_blobs (
                    schema_ver TEXT NOT NULL,
                    blob_sha TEXT NOT NULL,
                    body_blob BLOB NOT NULL,
                    PRIMARY KEY (schema_ver, blob_sha)
                );
                """
            )
            self.conn = conn
        except (OSError, sqlite3.Error):
            _close_quietly(conn)
            self.read_only = True
            self.conn = self._open_readonly_or_memory()

    def _open_readonly_or_memory(self) -> sqlite3.Connection:
        # Never use `immutable=1` on a shared live cache: a read-only sandbox cannot prove
        # no external writer is updating the WAL concurrently.
        if self.db_path.exists():
            ro_conn: sqlite3.Connection | None = None
            try:
                uri = f"file:{quote(str(self.db_path), safe='/:')}?mode=ro"
                ro_conn = sqlite3.connect(
                    uri, uri=True, timeout=_SQLITE_TIMEOUT_SECONDS
                )
                ro_conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
                return ro_conn
            except (OSError, sqlite3.Error):
                _close_quietly(ro_conn)
        mem = sqlite3.connect(":memory:")
        try:
            mem.executescript(
                """
                CREATE TABLE decl_blobs (schema_ver TEXT, blob_sha TEXT, decl_blob BLOB, tokens_blob BLOB, PRIMARY KEY (schema_ver, blob_sha));
                CREATE TABLE body_blobs (schema_ver TEXT, blob_sha TEXT, body_blob BLOB, PRIMARY KEY (schema_ver, blob_sha));
                """
            )
        except sqlite3.Error:
            _close_quietly(mem)
            raise
        return mem

    def __enter__(self) -> BlobAstCache:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if not self.read_only and self._wrote:
                try:
                    self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
                except sqlite3.Error:
                    pass
        finally:
            _close_quietly(self.conn)

    def load_decls(
        self,
        shas: set[str],
        *,
        load_tokens: bool = True,
    ) -> tuple[dict[str, DeclSkeleton], dict[str, frozenset[str]]]:
        decls: dict[str, DeclSkeleton] = {}
        tokens: dict[str, frozenset[str]] = {}
        if not shas:
            return decls, tokens
        rem: list[str] = []
        for s in shas:
            if s in self._mem_decls:
                d_mem, t_mem = self._mem_decls[s]
                decls[s] = d_mem
                if load_tokens:
                    tokens[s] = t_mem
            else:
                rem.append(s)
        # SQLite max variable chunking (900 per query)
        for i in range(0, len(rem), 900):
            chunk = rem[i : i + 900]
            placeholders = ",".join("?" for _ in chunk)
            try:
                if load_tokens:
                    cur = self.conn.execute(
                        f"SELECT blob_sha, decl_blob, tokens_blob FROM decl_blobs "
                        f"WHERE schema_ver = ? AND blob_sha IN ({placeholders})",
                        [INDEX_SCHEMA_VERSION, *chunk],
                    )
                    for sha, dp, tp in cur:
                        try:
                            decl = _load_decl_blob(dp)
                            toks = _load_tokens(tp)
                        except (
                            ValueError,
                            KeyError,
                            IndexError,
                            TypeError,
                            zlib.error,
                            json.JSONDecodeError,
                            UnicodeDecodeError,
                        ):
                            continue
                        decls[sha] = decl
                        tokens[sha] = toks
                else:
                    cur = self.conn.execute(
                        f"SELECT blob_sha, decl_blob FROM decl_blobs "
                        f"WHERE schema_ver = ? AND blob_sha IN ({placeholders})",
                        [INDEX_SCHEMA_VERSION, *chunk],
                    )
                    for sha, dp in cur:
                        try:
                            decl = _load_decl_blob(dp)
                        except (
                            ValueError,
                            KeyError,
                            IndexError,
                            TypeError,
                            zlib.error,
                            json.JSONDecodeError,
                            UnicodeDecodeError,
                        ):
                            continue
                        decls[sha] = decl
            except sqlite3.Error:
                continue
        return decls, tokens

    def load_bodies(self, shas: set[str]) -> dict[str, BodyFacts]:
        bodies: dict[str, BodyFacts] = {}
        if not shas:
            return bodies
        rem: list[str] = []
        for s in shas:
            if s in self._mem_bodies:
                bodies[s] = self._mem_bodies[s]
            else:
                rem.append(s)
        for i in range(0, len(rem), 900):
            chunk = rem[i : i + 900]
            placeholders = ",".join("?" for _ in chunk)
            try:
                cur = self.conn.execute(
                    f"SELECT blob_sha, body_blob FROM body_blobs "
                    f"WHERE schema_ver = ? AND blob_sha IN ({placeholders})",
                    [INDEX_SCHEMA_VERSION, *chunk],
                )
                for sha, bp in cur:
                    try:
                        body = _load_body_blob(bp)
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        zlib.error,
                        json.JSONDecodeError,
                        UnicodeDecodeError,
                    ):
                        continue
                    bodies[sha] = body
            except sqlite3.Error:
                continue
        return bodies

    def cache_decls_in_memory(
        self, rows: Iterable[tuple[str, DeclSkeleton, frozenset[str]]]
    ) -> None:
        for sha, decl, toks in rows:
            self._mem_decls[sha] = (decl, toks)

    def cache_full_in_memory(
        self, rows: Iterable[tuple[str, DeclSkeleton, BodyFacts, frozenset[str]]]
    ) -> None:
        for sha, decl, body, toks in rows:
            self._mem_decls[sha] = (decl, toks)
            self._mem_bodies[sha] = body

    def _handle_write_error(self, exc: sqlite3.Error) -> None:
        try:
            self.conn.rollback()
        except sqlite3.Error:
            pass
        if isinstance(exc, sqlite3.OperationalError) and _is_transient_lock_error(exc):
            self._consecutive_busy_errors += 1
            if self._consecutive_busy_errors >= _MAX_CONSECUTIVE_LOCK_RETRIES:
                self._lock_degraded = True
        else:
            self.read_only = True

    def store_decls(self, rows: list[tuple[str, DeclSkeleton, frozenset[str]]]) -> None:
        if not rows:
            return
        if self.read_only or self._lock_degraded:
            self.cache_decls_in_memory(rows)
            return
        encoded = [
            (sha, _dump_blob(decl), _dump_tokens(toks)) for sha, decl, toks in rows
        ]
        if not self.store_decl_batch_encoded(encoded):
            self.cache_decls_in_memory(rows)

    def store_decl_batch_encoded(self, rows: list[tuple[str, bytes, bytes]]) -> bool:
        if not rows or self.read_only or self._lock_degraded:
            return False
        db_rows = [(INDEX_SCHEMA_VERSION, sha, dp, tp) for sha, dp, tp in rows]
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO decl_blobs(schema_ver, blob_sha, decl_blob, tokens_blob) VALUES (?,?,?,?)",
                    db_rows,
                )
            self._wrote = True
            self._consecutive_busy_errors = 0
            return True
        except sqlite3.Error as exc:
            self._handle_write_error(exc)
            return False

    def store_full_batch_encoded(
        self, rows: list[tuple[str, bytes, bytes, bytes]]
    ) -> bool:
        if not rows or self.read_only or self._lock_degraded:
            return False
        decl_rows = [(INDEX_SCHEMA_VERSION, sha, dp, tp) for sha, dp, _, tp in rows]
        body_rows = [(INDEX_SCHEMA_VERSION, sha, bp) for sha, _, bp, _ in rows]
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO decl_blobs(schema_ver, blob_sha, decl_blob, tokens_blob) VALUES (?,?,?,?)",
                    decl_rows,
                )
                self.conn.executemany(
                    "INSERT OR REPLACE INTO body_blobs(schema_ver, blob_sha, body_blob) VALUES (?,?,?)",
                    body_rows,
                )
            self._wrote = True
            self._consecutive_busy_errors = 0
            return True
        except sqlite3.Error as exc:
            self._handle_write_error(exc)
            return False

    def store_batch(
        self, rows: list[tuple[str, DeclSkeleton, BodyFacts, frozenset[str]]]
    ) -> None:
        if not rows:
            return
        if self.read_only or self._lock_degraded:
            self.cache_full_in_memory(rows)
            return
        decl_rows = [
            (
                INDEX_SCHEMA_VERSION,
                sha,
                _dump_blob(decl),
                _dump_tokens(toks),
            )
            for sha, decl, _, toks in rows
        ]
        body_rows = [
            (
                INDEX_SCHEMA_VERSION,
                sha,
                _dump_blob(body),
            )
            for sha, _, body, _ in rows
        ]
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO decl_blobs(schema_ver, blob_sha, decl_blob, tokens_blob) VALUES (?,?,?,?)",
                    decl_rows,
                )
                self.conn.executemany(
                    "INSERT OR REPLACE INTO body_blobs(schema_ver, blob_sha, body_blob) VALUES (?,?,?)",
                    body_rows,
                )
            self._wrote = True
            self._consecutive_busy_errors = 0
        except sqlite3.Error as exc:
            self._handle_write_error(exc)
            self.cache_full_in_memory(rows)
