"""Git revision and unified-diff plumbing for impact analysis."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hamlets.core.snapshot import run_git

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileChange:
    status: str  # M | A | D | R100 | R085 | C...
    old_path: str | None
    new_path: str | None
    old_ranges: list[tuple[int, int]] = field(default_factory=list)
    new_ranges: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class ParsedGitDiff:
    changes: list[FileChange] = field(default_factory=list)
    non_py_files_skipped: int = 0


def _ranges_overlap(a_start: int, a_end: int, ranges: list[tuple[int, int]]) -> bool:
    for rs, re_ in ranges:
        if a_start <= re_ and rs <= a_end:
            return True
    return False


def _git_output(repo: Path, args: list[str], binary: bool = False) -> Any:
    proc = run_git(repo, args, text=False, check=True)
    return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")


def resolve_diff_revisions(
    repo: Path,
    base: str,
    head: str | None,
    diff_mode: str,
) -> tuple[str, str | None]:
    if diff_mode not in ("exact", "branch"):
        raise ValueError(f"diff_mode must be 'exact' or 'branch', got: {diff_mode}")
    effective_head = (
        _git_output(repo, ["rev-parse", f"{head}^{{commit}}"]).strip() if head else None
    )
    if diff_mode == "branch":
        target_ref = effective_head or "HEAD"
        effective_base = _git_output(repo, ["merge-base", base, target_ref]).strip()
    else:
        effective_base = _git_output(repo, ["rev-parse", f"{base}^{{commit}}"]).strip()
    return effective_base, effective_head


def parse_git_diff(
    repo: Path,
    effective_base: str,
    effective_head: str | None,
) -> ParsedGitDiff:
    """Parse git diff -M (--name-status -z + --unified=0) and untracked .py files in worktree mode."""
    rev_args = [effective_base, effective_head] if effective_head else [effective_base]
    git_cfg = [
        "-c",
        "diff.noprefix=false",
        "-c",
        "diff.mnemonicPrefix=false",
        "-c",
        "core.quotepath=false",
    ]

    ns_raw: bytes = _git_output(
        repo, [*git_cfg, "diff", "-M", "--name-status", "-z", *rev_args], binary=True
    )
    tokens = ns_raw.split(b"\0")
    result = ParsedGitDiff()
    by_new: dict[str, FileChange] = {}
    by_old: dict[str, FileChange] = {}

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        i += 1
        if not tok:
            continue
        st = tok.decode("ascii", errors="replace")
        if st.startswith(("R", "C")):
            if i + 1 >= len(tokens):
                break
            old_p = tokens[i].decode("utf-8", errors="surrogateescape")
            new_p = tokens[i + 1].decode("utf-8", errors="surrogateescape")
            i += 2
            if old_p.endswith(".py") and new_p.endswith(".py"):
                fc = FileChange(status=st, old_path=old_p, new_path=new_p)
            else:
                result.non_py_files_skipped += 1
                if new_p.endswith(".py"):
                    fc = FileChange(status="A", old_path=None, new_path=new_p)
                elif old_p.endswith(".py") and st.startswith("R"):
                    fc = FileChange(status="D", old_path=old_p, new_path=None)
                else:
                    continue
        else:
            if i >= len(tokens):
                break
            p = tokens[i].decode("utf-8", errors="surrogateescape")
            i += 1
            if not p.endswith(".py"):
                result.non_py_files_skipped += 1
                continue
            if st == "D":
                fc = FileChange(status="D", old_path=p, new_path=None)
            elif st == "A":
                fc = FileChange(status="A", old_path=None, new_path=p)
            else:
                fc = FileChange(status=st, old_path=p, new_path=p)
        result.changes.append(fc)
        if fc.old_path:
            by_old[fc.old_path] = fc
        if fc.new_path:
            by_new[fc.new_path] = fc

    # Parse --unified=0 hunks
    u_txt: str = _git_output(
        repo,
        [*git_cfg, "diff", "-M", "--unified=0", "--no-color", *rev_args],
        binary=False,
    )
    cur_fc: FileChange | None = None
    cur_old_header: str | None = None
    for line in u_txt.splitlines():
        if line.startswith("diff --git "):
            cur_fc = None
            cur_old_header = None
            continue
        if line.startswith("--- "):
            p = line[4:].strip()
            cur_old_header = (
                p[2:] if p.startswith("a/") else (None if p == "/dev/null" else p)
            )
            continue
        if line.startswith("+++ "):
            p = line[4:].strip()
            new_h = p[2:] if p.startswith("b/") else (None if p == "/dev/null" else p)
            if new_h and new_h in by_new:
                cur_fc = by_new[new_h]
            elif cur_old_header and cur_old_header in by_old:
                cur_fc = by_old[cur_old_header]
            else:
                cur_fc = None
            continue
        if cur_fc is not None and line.startswith("@@ "):
            m = _HUNK_RE.match(line)
            if not m:
                continue
            o_start = int(m.group(1))
            o_cnt = int(m.group(2)) if m.group(2) is not None else 1
            n_start = int(m.group(3))
            n_cnt = int(m.group(4)) if m.group(4) is not None else 1
            if o_cnt > 0:
                cur_fc.old_ranges.append((o_start, o_start + o_cnt - 1))
            if n_cnt > 0:
                cur_fc.new_ranges.append((n_start, n_start + n_cnt - 1))

    # Overlay untracked `.py` files when diffing against working tree
    if effective_head is None:
        untracked_raw: bytes = _git_output(
            repo, ["ls-files", "--others", "--exclude-standard", "-z"], binary=True
        )
        for entry in untracked_raw.split(b"\0"):
            if not entry:
                continue
            rel = entry.decode("utf-8", errors="surrogateescape")
            if not rel.endswith(".py"):
                result.non_py_files_skipped += 1
                continue
            if rel in by_new:
                continue
            fc = FileChange(
                status="A", old_path=None, new_path=rel, new_ranges=[(1, 10**9)]
            )
            result.changes.append(fc)
            by_new[rel] = fc

    return result
