"""Read-only repository snapshot providers and external SQLite blob-SHA AST cache.

Never writes into the analyzed repository.
"""

from __future__ import annotations

import concurrent.futures
import io
import multiprocessing
import os
import subprocess
import sys
import time
import tokenize
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hamlets.core.cache import (
    BlobAstCache,
    _dump_blob,
    _dump_tokens,
    _load_body_blob,
    _load_decl_blob,
    _load_tokens,
    git_blob_sha1,
)
from hamlets.core.cache import default_cache_path as default_cache_path
from hamlets.core.facts import BodyFacts, DeclSkeleton
from hamlets.core.index import extract_decl_and_tokens, extract_file_facts

_ORIG_EXTRACT_DECL_AND_TOKENS = extract_decl_and_tokens
_ORIG_EXTRACT_FILE_FACTS = extract_file_facts
_PARALLEL_THRESHOLD = 256


@dataclass(frozen=True)
class SnapshotStats:
    total_py_files: int
    unique_blobs: int
    cache_hits: int
    cache_misses: int
    load_ms: float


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


def _worker_index_decls_chunk(
    chunk: list[tuple[str, bytes]],
) -> list[tuple[str, bytes, bytes]]:
    out: list[tuple[str, bytes, bytes]] = []
    for sha, raw in chunk:
        decl, tokens = extract_decl_and_tokens(raw)
        out.append((sha, _dump_blob(decl), _dump_tokens(tokens)))
    return out


def _worker_index_full_chunk(
    chunk: list[tuple[str, bytes]],
) -> list[tuple[str, bytes, bytes, bytes]]:
    out: list[tuple[str, bytes, bytes, bytes]] = []
    for sha, raw in chunk:
        decl, body, tokens = extract_file_facts(raw)
        out.append((sha, _dump_blob(decl), _dump_blob(body), _dump_tokens(tokens)))
    return out


class SnapshotGitError(RuntimeError):
    """Git object or repository read error while materializing a snapshot."""


_OFFLINE_GIT_ENV_OVERRIDES: dict[str, str] = {
    # Enforce strict offline, read-only Git access (never lazy-fetch promisor objects,
    # never acquire optional index locks, never block waiting for interactive credentials).
    "GIT_NO_LAZY_FETCH": "1",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
}


def offline_git_env() -> dict[str, str]:
    """Build subprocess environment enforcing strictly offline, lock-free Git reads."""
    env = os.environ.copy()
    env.update(_OFFLINE_GIT_ENV_OVERRIDES)
    return env


def run_git(
    repo: Path,
    args: Sequence[str],
    *,
    input: bytes | None = None,
    text: bool = False,
    check: bool = True,
) -> subprocess.CompletedProcess[Any]:
    """Run a read-only Git command against `repo` without network or lock side effects."""
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        input=input,
        capture_output=True,
        text=text,
        check=check,
        env=offline_git_env(),
    )


def _run_git_bytes(repo: Path, args: list[str]) -> bytes:
    return run_git(repo, args, text=False, check=True).stdout


def _run_git_text(repo: Path, args: list[str]) -> str:
    return run_git(repo, args, text=True, check=True).stdout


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
        self.stats = self._populate_decls(
            reuse_from=reuse_from, eager_paths=eager_paths
        )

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
        if not repo.exists():
            raise FileNotFoundError(f"Repository path not found: {repo}")
        resolved = _run_git_text(repo, ["rev-parse", f"{rev}^{{commit}}"]).strip()
        out = _run_git_bytes(repo, ["ls-tree", "-r", "-z", resolved])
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
        eager_paths = (
            eager_path_filter(set(path_to_sha.keys()))
            if eager_path_filter is not None
            else None
        )
        return cls(
            repo,
            rev,
            path_to_sha,
            {},
            resolved,
            False,
            cache,
            reuse_from=reuse_from,
            eager_paths=eager_paths,
            load_tokens=load_tokens,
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
        if not repo.exists():
            raise FileNotFoundError(f"Repository path not found: {repo}")
        is_git = (repo / ".git").exists() or run_git(
            repo, ["rev-parse", "--is-inside-work-tree"], check=False
        ).returncode == 0

        path_to_sha: dict[str, str] = {}
        disk_overrides: dict[str, bytes] = {}

        if is_git:
            head_proc = run_git(repo, ["rev-parse", "HEAD"], text=True, check=False)
            resolved = (
                head_proc.stdout.strip() if head_proc.returncode == 0 else "WORKTREE"
            )
            # Read clean index entries first (fast, zero file reads for clean tracked files)
            ls_out = _run_git_bytes(repo, ["ls-files", "-s", "-z"])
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
            st_out = _run_git_bytes(
                repo,
                [
                    "status",
                    "--porcelain",
                    "-z",
                    "--untracked-files=all",
                ],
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
            eager_paths = (
                eager_path_filter(set(path_to_sha.keys()))
                if eager_path_filter is not None
                else None
            )
            return cls(
                repo,
                None,
                path_to_sha,
                disk_overrides,
                resolved,
                dirty,
                cache,
                reuse_from=reuse_from,
                eager_paths=eager_paths,
                load_tokens=load_tokens,
            )

        # Plain non-git directory (e.g., isolated unit test fixtures)
        for p in sorted(repo.rglob("*.py")):
            if any(
                part.startswith(".") or part == "__pycache__"
                for part in p.relative_to(repo).parts
            ):
                continue
            rel = p.relative_to(repo).as_posix()
            raw = p.read_bytes()
            sha = git_blob_sha1(raw)
            path_to_sha[rel] = sha
            disk_overrides[sha] = raw
        eager_paths = (
            eager_path_filter(set(path_to_sha.keys()))
            if eager_path_filter is not None
            else None
        )
        return cls(
            repo,
            None,
            path_to_sha,
            disk_overrides,
            "DIRECTORY",
            False,
            cache,
            reuse_from=reuse_from,
            eager_paths=eager_paths,
            load_tokens=load_tokens,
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
            proc = run_git(
                self.repo,
                ["cat-file", "--batch"],
                input=payload,
                text=False,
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
                if len(header) >= 2 and header[1] == "missing":
                    raise SnapshotGitError(
                        f"Git object missing from local repository: {header[0]} "
                        "(offline mode disables lazy fetch; repository may be a partial or shallow clone)"
                    )
                if len(header) < 3:
                    continue
                sha = header[0]
                size = int(header[2])
                result[sha] = buf[pos : pos + size]
                pos += size + 1  # skip trailing LF
        for sha in shas:
            if sha not in result:
                raise SnapshotGitError(
                    f"Git object missing from local repository: {sha} "
                    "(offline mode disables lazy fetch; repository may be a partial or shallow clone)"
                )
        return result

    def _index_decls_only(self, shas: set[str], *, keep_tokens: bool = True) -> None:
        """Phase 1 cold indexing: extract DeclSkeleton + tokens only (defer BodyFacts until demanded)."""
        if not shas:
            return
        git_blobs = self._read_git_blobs_batch(
            sorted(shas - self._disk_overrides.keys())
        )
        items = [
            (
                sha,
                self._disk_overrides[sha]
                if sha in self._disk_overrides
                else git_blobs[sha],
            )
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
                    chunks = [
                        items[i : i + chunk_size]
                        for i in range(0, len(items), chunk_size)
                    ]
                    encoded_rows: list[tuple[str, bytes, bytes]] = []
                    with pool:
                        for part in pool.map(_worker_index_decls_chunk, chunks):
                            encoded_rows.extend(part)
                    stored = self._cache.store_decl_batch_encoded(encoded_rows)
                    mem_rows: list[tuple[str, DeclSkeleton, frozenset[str]]] = []
                    for sha, dp, tp in encoded_rows:
                        decl = _load_decl_blob(dp)
                        self.decls[sha] = decl
                        if keep_tokens:
                            toks = _load_tokens(tp)
                            self.tokens[sha] = toks
                        if not stored:
                            mem_rows.append(
                                (
                                    sha,
                                    decl,
                                    self.tokens[sha]
                                    if keep_tokens
                                    else _load_tokens(tp),
                                )
                            )
                    if mem_rows:
                        self._cache.cache_decls_in_memory(mem_rows)
                    return
            except _PARALLEL_FALLBACK_ERRORS:
                pass

        rows: list[tuple[str, DeclSkeleton, frozenset[str]]] = []
        for sha, raw in items:
            decl, tokens = extract_decl_and_tokens(raw)
            self.decls[sha] = decl
            if keep_tokens:
                self.tokens[sha] = tokens
            rows.append((sha, decl, tokens))
        if rows:
            self._cache.store_decls(rows)

    def _index_blobs(self, shas: set[str]) -> None:
        if not shas:
            return
        git_blobs = self._read_git_blobs_batch(
            sorted(shas - self._disk_overrides.keys())
        )
        items = [
            (
                sha,
                self._disk_overrides[sha]
                if sha in self._disk_overrides
                else git_blobs[sha],
            )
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
                    chunks = [
                        items[i : i + chunk_size]
                        for i in range(0, len(items), chunk_size)
                    ]
                    encoded_rows: list[tuple[str, bytes, bytes, bytes]] = []
                    with pool:
                        for part in pool.map(_worker_index_full_chunk, chunks):
                            encoded_rows.extend(part)
                    stored = self._cache.store_full_batch_encoded(encoded_rows)
                    mem_rows: list[
                        tuple[str, DeclSkeleton, BodyFacts, frozenset[str]]
                    ] = []
                    for sha, dp, bp, tp in encoded_rows:
                        decl = _load_decl_blob(dp)
                        body = _load_body_blob(bp)
                        toks = _load_tokens(tp)
                        self.decls[sha] = decl
                        self.tokens[sha] = toks
                        self._bodies_mem[sha] = body
                        if not stored:
                            mem_rows.append((sha, decl, body, toks))
                    if mem_rows:
                        self._cache.cache_full_in_memory(mem_rows)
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
            target_shas = {
                self.path_to_sha[p] for p in eager_paths if p in self.path_to_sha
            }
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
                d_loaded, t_loaded = self._cache.load_decls(
                    remaining, load_tokens=self._load_tokens
                )
                self.decls.update(d_loaded)
                if self._load_tokens:
                    self.tokens.update(t_loaded)
        else:
            self.decls, self.tokens = self._cache.load_decls(
                target_shas, load_tokens=self._load_tokens
            )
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

    def ensure_decls(
        self, rel_paths: Iterable[str], *, load_tokens: bool | None = None
    ) -> None:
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
        d_loaded, t_loaded = self._cache.load_decls(
            needed_shas, load_tokens=want_tokens
        )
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
