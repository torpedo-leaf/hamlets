"""Read-only repository snapshot providers and external SQLite blob-SHA AST cache.

Never writes into the analyzed repository.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import multiprocessing
import os
import sqlite3
import subprocess
import sys
import time
import tokenize
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hamlets.core.index import (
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
    extract_decl_and_tokens,
    extract_file_facts,
)

_ORIG_EXTRACT_DECL_AND_TOKENS = extract_decl_and_tokens
_ORIG_EXTRACT_FILE_FACTS = extract_file_facts
_PARALLEL_THRESHOLD = 256
_TOKENS_MAGIC = "HTOK1:"

try:
    import concurrent.interpreters as _conc_interp  # type: ignore[attr-defined]

    _PARALLEL_FALLBACK_ERRORS: tuple[type[BaseException], ...] = (
        OSError,
        PermissionError,
        concurrent.futures.BrokenExecutor,
        RuntimeError,
        TypeError,
        _conc_interp.InterpreterError,
    )
except ImportError:
    _PARALLEL_FALLBACK_ERRORS = (
        OSError,
        PermissionError,
        concurrent.futures.BrokenExecutor,
        RuntimeError,
        TypeError,
    )


def _is_safe_cli_main() -> bool:
    """True only when invoked via Hamlets' own CLI entrypoint (safe to spawn without re-running user code)."""
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return False
    spec = getattr(main_mod, "__spec__", None)
    if spec is not None and getattr(spec, "name", None) == "hamlets.cli":
        return True
    main_file = getattr(main_mod, "__file__", None)
    if not main_file or not os.path.isfile(main_file):
        return False
    base = os.path.basename(main_file)
    if base not in ("hamlets", "hamlets.exe", "hamlets-script.py"):
        return False
    # Verify the console script is actually the generated hamlets.cli launcher, not an arbitrary user script.
    try:
        head = Path(main_file).read_bytes()[:512]
    except OSError:
        return False
    return b"hamlets.cli" in head and b"__main__" in head


def _make_parallel_executor(max_workers: int) -> concurrent.futures.Executor | None:
    """Choose a safe true-parallel stdlib executor without forking open SQLite WAL handles.

    - Python 3.14+: subinterpreters (`InterpreterPoolExecutor`) never fork OS handles or re-run `__main__`.
    - Python 3.11–3.13: spawn `ProcessPoolExecutor` only under Hamlets' own CLI entrypoint (never fork
      across an open SQLite WAL connection, and never re-execute an arbitrary user library script).
    """
    interp_cls = getattr(concurrent.futures, "InterpreterPoolExecutor", None)
    if interp_cls is not None:
        return interp_cls(max_workers=max_workers)
    if _is_safe_cli_main():
        return concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=multiprocessing.get_context("spawn"),
        )
    return None


def _worker_index_decls_chunk(chunk: list[tuple[str, bytes]]) -> list[tuple[str, bytes, bytes]]:
    out: list[tuple[str, bytes, bytes]] = []
    for sha, raw in chunk:
        decl, tokens = extract_decl_and_tokens(raw)
        out.append((sha, _dump_blob(decl), _dump_tokens(tokens)))
    return out


def _worker_index_full_chunk(chunk: list[tuple[str, bytes]]) -> list[tuple[str, bytes, bytes, bytes]]:
    out: list[tuple[str, bytes, bytes, bytes]] = []
    for sha, raw in chunk:
        decl, body, tokens = extract_file_facts(raw)
        out.append((sha, _dump_blob(decl), _dump_blob(body), _dump_tokens(tokens)))
    return out

# Schema-direct JSON + zlib codec for SQLite cache (replaces unsafe pickle deserialization).
# DeclSkeleton/BodyFacts use NamedTuples so C json.dumps serializes them directly without
# intermediate list trees, and NamedTuple._make deserializes in C without frozen-dataclass overhead.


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
        _tuple([TopBindingFact(x[0], x[1], _tuple(x[2]), x[3], x[4], x[5]) for x in r[5]]),
        _tuple([
            FuncDecl(
                x[0], x[1], x[2], x[3], _tuple(x[4]),
                _tuple(_map(_tuple, x[5])),
                _tuple(_map(_tuple, x[6])),
                x[7], x[8],
                _tuple(_map(_tuple, x[9])),
                _tuple(_map(_mk_ps, x[10])),
            )
            for x in r[6]
        ]),
        _tuple([
            ClassDecl(
                x[0], x[1], x[2], x[3],
                _tuple(_map(_mk_base, x[4])),
                _tuple([
                    MethodDecl(
                        m[0], m[1], m[2], m[3], m[4], _tuple(m[5]),
                        _tuple(_map(_tuple, m[6])),
                        _tuple(_map(_tuple, m[7])),
                        m[8], m[9], m[10], m[11],
                        _tuple(_map(_tuple, m[12])),
                        _tuple(_map(_mk_ps, m[13])),
                    )
                    for m in x[5]
                ]),
                _tuple(_map(_mk_cattr, x[6])),
                _tuple(_map(_mk_sub, x[7])),
                _tuple(_map(_mk_reb, x[8])),
                x[9], _tuple(x[10]), _tuple(_map(_tuple, x[11])),
            )
            for x in r[7]
        ]),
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
            _tuple([_sc(sc[0], sc[1], _tuple(sc[2]), sc[3]) for sc in s[6]]) if s[6] else (),
            _tuple([
                _cf(
                    c[0], c[1], c[2], c[3], _tuple(c[4]), _tuple(c[5]), c[6],
                    _cs(c[7][0], c[7][1], c[7][2], _tuple(c[7][3]), _tuple(_map(_tuple, c[7][4]))),
                    _tuple(c[8]), c[9],
                    _tuple([_gf(gf[0], gf[1], gf[2]) for gf in c[10]]) if c[10] else (),
                )
                for c in s[7]
            ]) if s[7] else (),
            _tuple(_map(_mk_vr, s[8])) if s[8] else (),
            _tuple(s[9]) if s[9] else (),
            _tuple(_map(_mk_de, s[10])) if s[10] else (),
            _tuple([
                _gfact(g[0], g[1], g[2], g[3], _tuple(g[4]), _tuple(g[5]), _tuple(g[6]))
                for g in s[11]
            ]) if s[11] else (),
            _tuple([
                _sw(
                    w[0], w[1], _tuple(w[2]), w[3], _tuple(w[4]),
                    _tuple([_gf(gf[0], gf[1], gf[2]) for gf in w[5]]) if w[5] else (),
                )
                for w in s[12]
            ]) if s[12] else (),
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


def _dump_blob(obj: DeclSkeleton | BodyFacts) -> bytes:
    if isinstance(obj, DeclSkeleton):
        payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    elif isinstance(obj, BodyFacts):
        payload = json.dumps(obj, separators=(",", ":"), ensure_ascii=True, default=_json_default).encode("ascii")
    else:
        raise TypeError(f"Unsupported cache serialization type: {type(obj).__name__}")
    return zlib.compress(payload, level=1)


def _load_decl_blob(data: bytes) -> DeclSkeleton:
    return _dec_decl(json.loads(zlib.decompress(data).decode("ascii")))


def _load_body_blob(data: bytes) -> BodyFacts:
    return _dec_body(json.loads(zlib.decompress(data).decode("ascii")))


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


@dataclass(frozen=True)
class SnapshotStats:
    total_py_files: int
    unique_blobs: int
    cache_hits: int
    cache_misses: int
    load_ms: float


class BlobAstCache:
    """Two-table SQLite cache separating lightweight DeclSkeleton + token index from heavy BodyFacts.

    Gracefully falls back to immutable read-only SQLite (or in-memory) inside read-only sandboxes.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or default_cache_path()
        self.read_only = False
        self._wrote = False
        self._mem_decls: dict[str, tuple[DeclSkeleton, frozenset[str]]] = {}
        self._mem_bodies: dict[str, BodyFacts] = {}
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(self.db_path))
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self.conn.executescript(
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
        except (OSError, sqlite3.OperationalError):
            self.read_only = True
            if self.db_path.exists():
                uri = f"file:{self.db_path}?mode=ro&immutable=1"
                self.conn = sqlite3.connect(uri, uri=True)
            else:
                self.conn = sqlite3.connect(":memory:")
                self.conn.executescript(
                    """
                    CREATE TABLE decl_blobs (schema_ver TEXT, blob_sha TEXT, decl_blob BLOB, tokens_blob BLOB, PRIMARY KEY (schema_ver, blob_sha));
                    CREATE TABLE body_blobs (schema_ver TEXT, blob_sha TEXT, body_blob BLOB, PRIMARY KEY (schema_ver, blob_sha));
                    """
                )

    def close(self) -> None:
        if not self.read_only and self._wrote:
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
        self.conn.close()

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
                        except (ValueError, KeyError, IndexError, TypeError, zlib.error, json.JSONDecodeError, UnicodeDecodeError):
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
                        except (ValueError, KeyError, IndexError, TypeError, zlib.error, json.JSONDecodeError, UnicodeDecodeError):
                            continue
                        decls[sha] = decl
            except sqlite3.OperationalError:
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
            except sqlite3.OperationalError:
                continue
            for sha, bp in cur:
                try:
                    body = _load_body_blob(bp)
                except (ValueError, KeyError, IndexError, TypeError, zlib.error, json.JSONDecodeError, UnicodeDecodeError):
                    continue
                bodies[sha] = body
        return bodies

    def store_decl_batch_encoded(self, rows: list[tuple[str, bytes, bytes]]) -> None:
        if not rows or self.read_only:
            return
        db_rows = [(INDEX_SCHEMA_VERSION, sha, dp, tp) for sha, dp, tp in rows]
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO decl_blobs(schema_ver, blob_sha, decl_blob, tokens_blob) VALUES (?,?,?,?)",
                    db_rows,
                )
            self._wrote = True
        except sqlite3.OperationalError:
            self.read_only = True

    def store_full_batch_encoded(self, rows: list[tuple[str, bytes, bytes, bytes]]) -> None:
        if not rows or self.read_only:
            return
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
        except sqlite3.OperationalError:
            self.read_only = True

    def store_batch(self, rows: list[tuple[str, DeclSkeleton, BodyFacts, frozenset[str]]]) -> None:
        if not rows:
            return
        if self.read_only:
            for sha, decl, body, toks in rows:
                self._mem_decls[sha] = (decl, toks)
                self._mem_bodies[sha] = body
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
        except sqlite3.OperationalError:
            self.read_only = True
            for sha, decl, body, toks in rows:
                self._mem_decls[sha] = (decl, toks)
                self._mem_bodies[sha] = body


class SourceSnapshot:
    """Immutable view of a repository's `.py` files at a Git revision or working tree."""

    def __init__(
        self,
        repo: Path,
        rev: str | None,
        path_to_sha: dict[str, str],
        disk_overrides: dict[str, bytes],
        resolved_sha: str,
        dirty: bool,
        cache: BlobAstCache,
        *,
        reuse_from: SourceSnapshot | None = None,
        eager_paths: set[str] | None = None,
        load_tokens: bool = True,
    ) -> None:
        self.repo = repo
        self.rev = rev
        self.path_to_sha = path_to_sha
        self._disk_overrides = disk_overrides
        self.resolved_sha = resolved_sha
        self.dirty = dirty
        self._cache = cache
        self._load_tokens = load_tokens
        self.decls: dict[str, DeclSkeleton] = {}
        self.tokens: dict[str, frozenset[str]] = {}
        self._bodies_mem: dict[str, BodyFacts] = {}
        self._source_mem: dict[str, str] = {}
        self.stats = self._populate_decls(reuse_from=reuse_from, eager_paths=eager_paths)

    @classmethod
    def from_git_rev(
        cls,
        repo: Path,
        rev: str,
        cache: BlobAstCache,
        *,
        reuse_from: SourceSnapshot | None = None,
        eager_path_filter: Callable[[set[str]], set[str]] | None = None,
        load_tokens: bool = True,
    ) -> SourceSnapshot:
        resolved = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", f"{rev}^{{commit}}"],
            text=True,
        ).strip()
        out = subprocess.check_output(
            ["git", "-C", str(repo), "ls-tree", "-r", "-z", resolved],
        )
        path_to_sha: dict[str, str] = {}
        for entry in out.split(b"\0"):
            if not entry:
                continue
            meta, raw_path = entry.split(b"\t", 1)
            rel = raw_path.decode("utf-8", errors="surrogateescape")
            if not rel.endswith(".py"):
                continue
            parts = meta.decode("ascii").split()
            if len(parts) >= 3 and parts[1] == "blob":
                path_to_sha[rel] = parts[2]
        eager_paths = eager_path_filter(set(path_to_sha.keys())) if eager_path_filter is not None else None
        return cls(
            repo, rev, path_to_sha, {}, resolved, False, cache,
            reuse_from=reuse_from, eager_paths=eager_paths, load_tokens=load_tokens,
        )

    @classmethod
    def from_worktree(
        cls,
        repo: Path,
        cache: BlobAstCache,
        *,
        reuse_from: SourceSnapshot | None = None,
        eager_path_filter: Callable[[set[str]], set[str]] | None = None,
        load_tokens: bool = True,
    ) -> SourceSnapshot:
        is_git = (repo / ".git").exists() or subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
        ).returncode == 0

        path_to_sha: dict[str, str] = {}
        disk_overrides: dict[str, bytes] = {}

        if is_git:
            head_proc = subprocess.run(
                ["git", "-C", str(repo), "rev-parse", "HEAD"],
                text=True,
                capture_output=True,
            )
            resolved = head_proc.stdout.strip() if head_proc.returncode == 0 else "WORKTREE"
            # Read clean index entries first (fast, zero file reads for clean tracked files)
            ls_out = subprocess.check_output(["git", "-C", str(repo), "ls-files", "-s", "-z"])
            for entry in ls_out.split(b"\0"):
                if not entry:
                    continue
                meta, raw_path = entry.split(b"\t", 1)
                rel = raw_path.decode("utf-8", errors="surrogateescape")
                if not rel.endswith(".py"):
                    continue
                parts = meta.decode("ascii").split()
                if len(parts) >= 2:
                    path_to_sha[rel] = parts[1]

            # Overlay modified/deleted/untracked files from working tree
            st_out = subprocess.check_output(
                ["git", "-C", str(repo), "status", "--porcelain", "-z", "--untracked-files=all"]
            )
            dirty = bool(st_out)
            entries = st_out.split(b"\0")
            i = 0
            while i < len(entries):
                item = entries[i]
                i += 1
                if not item or len(item) < 4:
                    continue
                xy = item[:2].decode("ascii", errors="replace")
                rel = item[3:].decode("utf-8", errors="surrogateescape")
                if xy[0] in ("R", "C"):
                    # Next NUL entry is original path in porcelain -z
                    i += 1
                if not rel.endswith(".py"):
                    continue
                full = repo / rel
                if not full.is_file():
                    path_to_sha.pop(rel, None)
                else:
                    raw = full.read_bytes()
                    sha = git_blob_sha1(raw)
                    path_to_sha[rel] = sha
                    disk_overrides[sha] = raw
            eager_paths = eager_path_filter(set(path_to_sha.keys())) if eager_path_filter is not None else None
            return cls(
                repo, None, path_to_sha, disk_overrides, resolved, dirty, cache,
                reuse_from=reuse_from, eager_paths=eager_paths, load_tokens=load_tokens,
            )

        # Plain non-git directory (e.g., isolated unit test fixtures)
        for p in sorted(repo.rglob("*.py")):
            if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(repo).parts):
                continue
            rel = p.relative_to(repo).as_posix()
            raw = p.read_bytes()
            sha = git_blob_sha1(raw)
            path_to_sha[rel] = sha
            disk_overrides[sha] = raw
        eager_paths = eager_path_filter(set(path_to_sha.keys())) if eager_path_filter is not None else None
        return cls(
            repo, None, path_to_sha, disk_overrides, "DIRECTORY", False, cache,
            reuse_from=reuse_from, eager_paths=eager_paths, load_tokens=load_tokens,
        )

    def _read_git_blobs_batch(self, shas: list[str]) -> dict[str, bytes]:
        if not shas:
            return {}
        result: dict[str, bytes] = {}
        # Chunked communicate() avoids OS pipe-buffer deadlock on 10k+ SHAs while bounding peak RAM
        chunk_size = 1000
        for start in range(0, len(shas), chunk_size):
            batch = shas[start : start + chunk_size]
            payload = ("\n".join(batch) + "\n").encode("ascii")
            proc = subprocess.run(
                ["git", "-C", str(self.repo), "cat-file", "--batch"],
                input=payload,
                capture_output=True,
                check=True,
            )
            buf = proc.stdout
            pos = 0
            n = len(buf)
            while pos < n:
                nl = buf.find(b"\n", pos)
                if nl == -1:
                    break
                header = buf[pos:nl].decode("ascii").strip().split()
                pos = nl + 1
                if len(header) < 3 or header[1] == "missing":
                    continue
                sha = header[0]
                size = int(header[2])
                result[sha] = buf[pos : pos + size]
                pos += size + 1  # skip trailing LF
        return result

    def _index_decls_only(self, shas: set[str], *, keep_tokens: bool = True) -> None:
        """Phase 1 cold indexing: extract DeclSkeleton + tokens only (defer BodyFacts until demanded)."""
        if not shas:
            return
        git_blobs = self._read_git_blobs_batch(sorted(shas - self._disk_overrides.keys()))
        items = [
            (sha, self._disk_overrides[sha] if sha in self._disk_overrides else git_blobs[sha])
            for sha in shas
        ]
        n_cpus = min(os.cpu_count() or 1, 8)
        if (
            len(items) >= _PARALLEL_THRESHOLD
            and n_cpus > 1
            and not self._cache.read_only
            and extract_decl_and_tokens is _ORIG_EXTRACT_DECL_AND_TOKENS
        ):
            try:
                pool = _make_parallel_executor(n_cpus)
                if pool is not None:
                    chunk_size = max(16, (len(items) + n_cpus * 4 - 1) // (n_cpus * 4))
                    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
                    encoded_rows: list[tuple[str, bytes, bytes]] = []
                    with pool:
                        for part in pool.map(_worker_index_decls_chunk, chunks):
                            encoded_rows.extend(part)
                    self._cache.store_decl_batch_encoded(encoded_rows)
                    for sha, dp, tp in encoded_rows:
                        decl = _load_decl_blob(dp)
                        self.decls[sha] = decl
                        if keep_tokens:
                            toks = _load_tokens(tp)
                            self.tokens[sha] = toks
                        if self._cache.read_only:
                            self._cache._mem_decls[sha] = (decl, self.tokens.get(sha) if keep_tokens else _load_tokens(tp))
                    return
            except _PARALLEL_FALLBACK_ERRORS:
                pass

        encoded_rows = []
        extracted: list[tuple[str, DeclSkeleton, frozenset[str]]] = []
        for sha, raw in items:
            decl, tokens = extract_decl_and_tokens(raw)
            self.decls[sha] = decl
            if keep_tokens:
                self.tokens[sha] = tokens
            if self._cache.read_only:
                self._cache._mem_decls[sha] = (decl, tokens)
            else:
                extracted.append((sha, decl, tokens))
                encoded_rows.append((sha, _dump_blob(decl), _dump_tokens(tokens)))
        if encoded_rows:
            self._cache.store_decl_batch_encoded(encoded_rows)
            if self._cache.read_only:
                for sha, decl, tokens in extracted:
                    self._cache._mem_decls[sha] = (decl, tokens)

    def _index_blobs(self, shas: set[str]) -> None:
        if not shas:
            return
        git_blobs = self._read_git_blobs_batch(sorted(shas - self._disk_overrides.keys()))
        items = [
            (sha, self._disk_overrides[sha] if sha in self._disk_overrides else git_blobs[sha])
            for sha in shas
        ]
        n_cpus = min(os.cpu_count() or 1, 8)
        if (
            len(items) >= _PARALLEL_THRESHOLD
            and n_cpus > 1
            and not self._cache.read_only
            and extract_file_facts is _ORIG_EXTRACT_FILE_FACTS
        ):
            try:
                pool = _make_parallel_executor(n_cpus)
                if pool is not None:
                    chunk_size = max(16, (len(items) + n_cpus * 4 - 1) // (n_cpus * 4))
                    chunks = [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
                    encoded_rows: list[tuple[str, bytes, bytes, bytes]] = []
                    with pool:
                        for part in pool.map(_worker_index_full_chunk, chunks):
                            encoded_rows.extend(part)
                    self._cache.store_full_batch_encoded(encoded_rows)
                    for sha, dp, bp, tp in encoded_rows:
                        decl = _load_decl_blob(dp)
                        body = _load_body_blob(bp)
                        toks = _load_tokens(tp)
                        self.decls[sha] = decl
                        self.tokens[sha] = toks
                        self._bodies_mem[sha] = body
                        if self._cache.read_only:
                            self._cache._mem_decls[sha] = (decl, toks)
                            self._cache._mem_bodies[sha] = body
                    return
            except _PARALLEL_FALLBACK_ERRORS:
                pass

        rows = []
        for sha, raw in items:
            # An absent source must not silently turn into an empty set of callers.
            decl, body, tokens = extract_file_facts(raw)
            self.decls[sha] = decl
            self.tokens[sha] = tokens
            self._bodies_mem[sha] = body
            rows.append((sha, decl, body, tokens))
        self._cache.store_batch(rows)

    def _populate_decls(
        self,
        *,
        reuse_from: SourceSnapshot | None = None,
        eager_paths: set[str] | None = None,
    ) -> SnapshotStats:
        t0 = time.monotonic()
        if eager_paths is not None:
            target_shas = {self.path_to_sha[p] for p in eager_paths if p in self.path_to_sha}
        else:
            target_shas = set(self.path_to_sha.values())
        if reuse_from is not None:
            src_decls = reuse_from.decls
            src_tokens = reuse_from.tokens
            src_bodies = reuse_from._bodies_mem
            remaining: set[str] = set()
            for sha in target_shas:
                if sha in src_decls and (not self._load_tokens or sha in src_tokens):
                    self.decls[sha] = src_decls[sha]
                    if self._load_tokens:
                        self.tokens[sha] = src_tokens[sha]
                    if sha in src_bodies:
                        self._bodies_mem[sha] = src_bodies[sha]
                else:
                    remaining.add(sha)
            if remaining:
                d_loaded, t_loaded = self._cache.load_decls(remaining, load_tokens=self._load_tokens)
                self.decls.update(d_loaded)
                if self._load_tokens:
                    self.tokens.update(t_loaded)
        else:
            self.decls, self.tokens = self._cache.load_decls(target_shas, load_tokens=self._load_tokens)
        missing = target_shas - self.decls.keys()
        if self._load_tokens:
            missing |= target_shas - self.tokens.keys()
        self._index_decls_only(missing, keep_tokens=self._load_tokens)
        return SnapshotStats(
            total_py_files=len(self.path_to_sha),
            unique_blobs=len(target_shas),
            cache_hits=len(target_shas) - len(missing),
            cache_misses=len(missing),
            load_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    def ensure_decls(self, rel_paths: Iterable[str], *, load_tokens: bool | None = None) -> None:
        """Demand-load DeclSkeletons (and optionally tokens) for requested paths in one batch."""
        want_tokens = self._load_tokens if load_tokens is None else load_tokens
        needed_shas: set[str] = set()
        for p in rel_paths:
            sha = self.path_to_sha.get(p)
            if not sha:
                continue
            if sha not in self.decls or (want_tokens and sha not in self.tokens):
                needed_shas.add(sha)
        if not needed_shas:
            return
        d_loaded, t_loaded = self._cache.load_decls(needed_shas, load_tokens=want_tokens)
        self.decls.update(d_loaded)
        if want_tokens:
            self.tokens.update(t_loaded)
        missing = needed_shas - self.decls.keys()
        if want_tokens:
            missing |= needed_shas - self.tokens.keys()
        if missing:
            self._index_decls_only(missing, keep_tokens=want_tokens)

    def get_decl(self, rel_path: str) -> DeclSkeleton:
        sha = self.path_to_sha[rel_path]
        if sha not in self.decls:
            self.ensure_decls((rel_path,))
        return self.decls[sha]

    def get_tokens(self, rel_path: str) -> frozenset[str]:
        sha = self.path_to_sha[rel_path]
        if sha not in self.tokens:
            self.ensure_decls((rel_path,), load_tokens=True)
        return self.tokens[sha]

    def get_bodies(self, rel_paths: set[str]) -> dict[str, BodyFacts]:
        """Demand-load BodyFacts ONLY for requested candidate files."""
        needed_shas: set[str] = set()
        for p in rel_paths:
            sha = self.path_to_sha.get(p)
            if sha and sha not in self._bodies_mem:
                needed_shas.add(sha)
        if needed_shas:
            self._bodies_mem.update(self._cache.load_bodies(needed_shas))
            # A declaration-only cache is valid. Recover only the requested bodies.
            self._index_blobs(needed_shas - self._bodies_mem.keys())
        return {
            p: self._bodies_mem[self.path_to_sha[p]]
            for p in rel_paths
            if p in self.path_to_sha
        }

    def get_source(self, rel_path: str) -> str:
        """Demand-read exact snapshot source text using Python's PEP 263 encoding detection."""
        sha = self.path_to_sha.get(rel_path)
        if not sha:
            raise KeyError(f"Path not found in snapshot: {rel_path}")
        if sha in self._source_mem:
            return self._source_mem[sha]
        if sha in self._disk_overrides:
            raw = self._disk_overrides[sha]
        else:
            raw_map = self._read_git_blobs_batch([sha])
            if sha not in raw_map:
                raise KeyError(f"Git blob not found for {rel_path} ({sha})")
            raw = raw_map[sha]
        try:
            enc, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
        except (SyntaxError, LookupError):
            enc = "utf-8"
        text = raw.decode(enc, errors="replace")
        self._source_mem[sha] = text
        return text
