"""Read-only repository snapshot providers and external SQLite blob-SHA AST cache.

Never writes into the analyzed repository.
"""

from __future__ import annotations

import hashlib
import io
import os
import pickle
import sqlite3
import subprocess
import time
import tokenize
from dataclasses import dataclass
from pathlib import Path

from hamlets.core.index import (
    INDEX_SCHEMA_VERSION,
    BodyFacts,
    DeclSkeleton,
    extract_file_facts,
)


def default_cache_path() -> Path:
    base = os.environ.get("HAMLETS_CACHE_DIR")
    if base:
        root = Path(base)
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        root = Path(xdg) / "hamlets" if xdg else Path.home() / ".cache" / "hamlets"
    return root / "ast_cache_v1.sqlite"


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
                    decl_pickle BLOB NOT NULL,
                    tokens_pickle BLOB NOT NULL,
                    PRIMARY KEY (schema_ver, blob_sha)
                );
                CREATE TABLE IF NOT EXISTS body_blobs (
                    schema_ver TEXT NOT NULL,
                    blob_sha TEXT NOT NULL,
                    body_pickle BLOB NOT NULL,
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
                    CREATE TABLE decl_blobs (schema_ver TEXT, blob_sha TEXT, decl_pickle BLOB, tokens_pickle BLOB, PRIMARY KEY (schema_ver, blob_sha));
                    CREATE TABLE body_blobs (schema_ver TEXT, blob_sha TEXT, body_pickle BLOB, PRIMARY KEY (schema_ver, blob_sha));
                    """
                )

    def close(self) -> None:
        if not self.read_only:
            try:
                self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.OperationalError:
                pass
        self.conn.close()

    def load_decls(self, shas: set[str]) -> tuple[dict[str, DeclSkeleton], dict[str, frozenset[str]]]:
        decls: dict[str, DeclSkeleton] = {}
        tokens: dict[str, frozenset[str]] = {}
        if not shas:
            return decls, tokens
        rem: list[str] = []
        for s in shas:
            if s in self._mem_decls:
                decls[s], tokens[s] = self._mem_decls[s]
            else:
                rem.append(s)
        # SQLite max variable chunking (900 per query)
        for i in range(0, len(rem), 900):
            chunk = rem[i : i + 900]
            placeholders = ",".join("?" for _ in chunk)
            cur = self.conn.execute(
                f"SELECT blob_sha, decl_pickle, tokens_pickle FROM decl_blobs "
                f"WHERE schema_ver = ? AND blob_sha IN ({placeholders})",
                [INDEX_SCHEMA_VERSION, *chunk],
            )
            for sha, dp, tp in cur:
                decls[sha] = pickle.loads(dp)
                tokens[sha] = pickle.loads(tp)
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
            cur = self.conn.execute(
                f"SELECT blob_sha, body_pickle FROM body_blobs "
                f"WHERE schema_ver = ? AND blob_sha IN ({placeholders})",
                [INDEX_SCHEMA_VERSION, *chunk],
            )
            for sha, bp in cur:
                bodies[sha] = pickle.loads(bp)
        return bodies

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
                pickle.dumps(decl, protocol=pickle.HIGHEST_PROTOCOL),
                pickle.dumps(toks, protocol=pickle.HIGHEST_PROTOCOL),
            )
            for sha, decl, _, toks in rows
        ]
        body_rows = [
            (
                INDEX_SCHEMA_VERSION,
                sha,
                pickle.dumps(body, protocol=pickle.HIGHEST_PROTOCOL),
            )
            for sha, _, body, _ in rows
        ]
        try:
            with self.conn:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO decl_blobs(schema_ver, blob_sha, decl_pickle, tokens_pickle) VALUES (?,?,?,?)",
                    decl_rows,
                )
                self.conn.executemany(
                    "INSERT OR REPLACE INTO body_blobs(schema_ver, blob_sha, body_pickle) VALUES (?,?,?)",
                    body_rows,
                )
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
    ) -> None:
        self.repo = repo
        self.rev = rev
        self.path_to_sha = path_to_sha
        self._disk_overrides = disk_overrides
        self.resolved_sha = resolved_sha
        self.dirty = dirty
        self._cache = cache
        self.decls: dict[str, DeclSkeleton] = {}
        self.tokens: dict[str, frozenset[str]] = {}
        self._bodies_mem: dict[str, BodyFacts] = {}
        self._source_mem: dict[str, str] = {}
        self.stats = self._populate_decls()

    @classmethod
    def from_git_rev(cls, repo: Path, rev: str, cache: BlobAstCache) -> SourceSnapshot:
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
        return cls(repo, rev, path_to_sha, {}, resolved, False, cache)

    @classmethod
    def from_worktree(cls, repo: Path, cache: BlobAstCache) -> SourceSnapshot:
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
            return cls(repo, None, path_to_sha, disk_overrides, resolved, dirty, cache)

        # Plain non-git directory (e.g., isolated unit test fixtures)
        for p in sorted(repo.rglob("*.py")):
            if any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(repo).parts):
                continue
            rel = p.relative_to(repo).as_posix()
            raw = p.read_bytes()
            sha = git_blob_sha1(raw)
            path_to_sha[rel] = sha
            disk_overrides[sha] = raw
        return cls(repo, None, path_to_sha, disk_overrides, "DIRECTORY", False, cache)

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

    def _index_blobs(self, shas: set[str]) -> None:
        if not shas:
            return
        git_blobs = self._read_git_blobs_batch(sorted(shas - self._disk_overrides.keys()))
        rows = []
        for sha in shas:
            # An absent source must not silently turn into an empty set of callers.
            raw = self._disk_overrides[sha] if sha in self._disk_overrides else git_blobs[sha]
            decl, body, tokens = extract_file_facts(raw)
            self.decls[sha] = decl
            self.tokens[sha] = tokens
            self._bodies_mem[sha] = body
            rows.append((sha, decl, body, tokens))
        self._cache.store_batch(rows)

    def _populate_decls(self) -> SnapshotStats:
        t0 = time.monotonic()
        unique_shas = set(self.path_to_sha.values())
        self.decls, self.tokens = self._cache.load_decls(unique_shas)
        missing = unique_shas - self.decls.keys()
        self._index_blobs(missing)
        return SnapshotStats(
            total_py_files=len(self.path_to_sha),
            unique_blobs=len(unique_shas),
            cache_hits=len(unique_shas) - len(missing),
            cache_misses=len(missing),
            load_ms=round((time.monotonic() - t0) * 1000.0, 2),
        )

    def get_decl(self, rel_path: str) -> DeclSkeleton:
        sha = self.path_to_sha[rel_path]
        return self.decls[sha]

    def get_tokens(self, rel_path: str) -> frozenset[str]:
        sha = self.path_to_sha[rel_path]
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
