"""Dual-snapshot Git diff engine, 5-state migration classifier, and cross-method guard chain analyzer.

Pure AST + Git subprocess only; never imports/executes target code or writes into target repo.
"""

from __future__ import annotations

import re
import subprocess
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from hamlets.core.index import ClassAttrDecl, DeclSkeleton, ParamSpec, ScopeBodyFacts, SelfAttrWriteFact
from hamlets.core.graph import SnapshotGraph
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot
from hamlets.schema import (
    AddedParamSpec,
    EvidenceItem,
    GuardChainItem,
    ImpactReport,
    MigrationItem,
    SigDiff,
    TargetInfo,
    TestHit,
    UnresolvedItem,
)

from hamlets.adapters.base import GenericAdapter, RepoConventions

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


@dataclass
class FileChange:
    status: str  # M | A | D | R100 | R085 | C...
    old_path: str | None
    new_path: str | None
    old_ranges: list[tuple[int, int]] = field(default_factory=list)
    new_ranges: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class DeletedSymbolInfo:
    old_path: str
    old_symbol: str  # "path::Name" or "path::Cls.meth" or "path::Cls.attr"
    short_name: str
    owner_cls: str | None
    granularity: str  # method | function | class | class_attr
    old_line: int
    explicit_new_symbol: str = ""
    explicit_new_path: str = ""


def _ranges_overlap(a_start: int, a_end: int, ranges: list[tuple[int, int]]) -> bool:
    for rs, re_ in ranges:
        if a_start <= re_ and rs <= a_end:
            return True
    return False


def _git_output(repo: Path, args: list[str], binary: bool = False) -> Any:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
    )
    return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace")


def resolve_diff_revisions(
    repo: Path,
    base: str,
    head: str | None,
    diff_mode: str,
) -> tuple[str, str | None]:
    if diff_mode not in ("exact", "branch"):
        raise ValueError(f"diff_mode must be 'exact' or 'branch', got: {diff_mode}")
    effective_head = _git_output(repo, ["rev-parse", f"{head}^{{commit}}"]).strip() if head else None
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
) -> list[FileChange]:
    """Parse git diff -M (--name-status -z + --unified=0) and untracked .py files in worktree mode."""
    rev_args = [effective_base, effective_head] if effective_head else [effective_base]
    git_cfg = ["-c", "diff.noprefix=false", "-c", "diff.mnemonicPrefix=false", "-c", "core.quotepath=false"]

    ns_raw: bytes = _git_output(repo, [*git_cfg, "diff", "-M", "--name-status", "-z", *rev_args], binary=True)
    tokens = ns_raw.split(b"\0")
    changes: list[FileChange] = []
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
            if not (old_p.endswith(".py") or new_p.endswith(".py")):
                continue
            fc = FileChange(status=st, old_path=old_p, new_path=new_p)
            changes.append(fc)
            by_old[old_p] = fc
            by_new[new_p] = fc
        else:
            if i >= len(tokens):
                break
            p = tokens[i].decode("utf-8", errors="surrogateescape")
            i += 1
            if not p.endswith(".py"):
                continue
            if st == "D":
                fc = FileChange(status="D", old_path=p, new_path=None)
                changes.append(fc)
                by_old[p] = fc
            elif st == "A":
                fc = FileChange(status="A", old_path=None, new_path=p)
                changes.append(fc)
                by_new[p] = fc
            else:
                fc = FileChange(status=st, old_path=p, new_path=p)
                changes.append(fc)
                by_old[p] = fc
                by_new[p] = fc

    # Parse --unified=0 hunks
    u_txt: str = _git_output(repo, [*git_cfg, "diff", "-M", "--unified=0", "--no-color", *rev_args], binary=False)
    cur_fc: FileChange | None = None
    cur_old_header: str | None = None
    for line in u_txt.splitlines():
        if line.startswith("diff --git "):
            cur_fc = None
            cur_old_header = None
            continue
        if line.startswith("--- "):
            p = line[4:].strip()
            cur_old_header = p[2:] if p.startswith("a/") else (None if p == "/dev/null" else p)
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
            if not rel.endswith(".py") or rel in by_new:
                continue
            fc = FileChange(status="A", old_path=None, new_path=rel, new_ranges=[(1, 10**9)])
            changes.append(fc)
            by_new[rel] = fc

    return changes


def _is_test_file(rel_path: str, adapter: RepoConventions | None) -> str | None:
    adp = adapter if adapter is not None else GenericAdapter()
    return adp.classify_test_subsystem(rel_path)


def _overlapping_hunks(
    start: int,
    end: int,
    ranges: list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    for rs, re_ in ranges:
        if start <= re_ and rs <= end:
            cs = max(start, rs)
            ce = min(end, re_)
            out.append((cs, ce))
    return tuple(sorted(set(out)))


def _diff_param_specs(
    base_params: tuple[ParamSpec, ...],
    head_params: tuple[ParamSpec, ...],
    *,
    is_bound_method: bool,
) -> SigDiff | None:
    if not base_params and not head_params:
        return None
    offset = 1 if is_bound_method else 0

    def norm_list(ps: tuple[ParamSpec, ...]) -> list[tuple[ParamSpec, int | None]]:
        res: list[tuple[ParamSpec, int | None]] = []
        for p in ps:
            if p.kind in ("vararg", "kwarg"):
                continue
            if p.pos_index is not None:
                if is_bound_method and p.pos_index == 0:
                    continue
                res.append((p, p.pos_index - offset))
            else:
                res.append((p, None))
        return res

    b_norm = norm_list(base_params)
    h_norm = norm_list(head_params)
    b_map = {p.name: (p, idx) for p, idx in b_norm}
    h_map = {p.name: (p, idx) for p, idx in h_norm}

    added_req: list[AddedParamSpec] = []
    added_opt: list[AddedParamSpec] = []
    reordered: list[str] = []
    default_changed: list[str] = []

    for p, idx in h_norm:
        if p.name not in b_map:
            spec = AddedParamSpec(
                name=p.name,
                pos_index=idx,
                kwonly=(p.kind == "kwonly"),
                has_default=p.has_default,
                default_repr=p.default_repr,
            )
            if p.has_default:
                added_opt.append(spec)
            else:
                added_req.append(spec)
        else:
            bp, bidx = b_map[p.name]
            if bidx != idx:
                reordered.append(p.name)
            if bp.has_default != p.has_default or (bp.has_default and p.has_default and bp.default_repr != p.default_repr):
                default_changed.append(p.name)

    removed = [p.name for p, _ in b_norm if p.name not in h_map]
    diff = SigDiff(
        added_required=tuple(added_req),
        added_optional=tuple(added_opt),
        removed=tuple(removed),
        reordered=tuple(reordered),
        default_changed=tuple(default_changed),
    )
    return None if diff.is_empty else diff


def _diff_param_sig(
    base_params: tuple[tuple[str, str], ...],
    head_params: tuple[tuple[str, str], ...],
) -> str:
    bmap = dict(base_params)
    hmap = dict(head_params)
    added = [f"{k}={v}" if v else k for k, v in head_params if k not in bmap]
    removed = [k for k, _ in base_params if k not in hmap]
    parts: list[str] = []
    if added:
        parts.append(f"added param: {', '.join(added)}")
    if removed:
        parts.append(f"removed param: {', '.join(removed)}")
    return "; ".join(parts)
def _import_lines_of(decl: DeclSkeleton) -> set[int]:
    lines: set[int] = set()
    for imp in decl.imports:
        end_ln = imp.end_lineno or imp.lineno
        for ln in range(imp.lineno, min(end_ln + 1, imp.lineno + 300)):
            lines.add(ln)
    return lines


def _extract_changed_symbols(
    changes: list[FileChange],
    base_snap: SourceSnapshot,
    head_graph: SnapshotGraph,
    adapter: RepoConventions | None,
) -> tuple[
    list[TargetInfo],
    list[DeletedSymbolInfo],
    dict[str, list[TargetInfo]],
    list[TestHit],
    list[tuple[str, str | None, str | None, list[tuple[int, int]] | None]],
    dict[str, str],
]:
    """Map FileChanges to AST-level TargetInfo, DeletedSymbolInfo, Added symbols, and Added tests."""
    targets: list[TargetInfo] = []
    seen_targets: dict[tuple[str, str], int] = {}
    deleted: list[DeletedSymbolInfo] = []
    added_by_name: dict[str, list[TargetInfo]] = defaultdict(list)
    added_tests: list[TestHit] = []
    changed_head_scopes: list[tuple[str, str | None, str | None, list[tuple[int, int]] | None]] = []
    scope_idx: dict[tuple[str, str | None, str | None], int] = {}
    old_to_new_path: dict[str, str] = {}

    def add_target(ti: TargetInfo) -> None:
        key = (ti.symbol, ti.change_kind)
        if key not in seen_targets:
            seen_targets[key] = len(targets)
            targets.append(ti)
        else:
            idx = seen_targets[key]
            cur = targets[idx]
            merged_hunks = tuple(sorted(set(cur.modified_hunks) | set(ti.modified_hunks)))
            targets[idx] = replace(
                cur,
                sig_change=cur.sig_change or ti.sig_change,
                sig_diff=cur.sig_diff or ti.sig_diff,
                modified_hunks=merged_hunks,
            )

    def add_scope(
        p: str,
        cls: str | None,
        fn: str | None,
        hunk_ranges: list[tuple[int, int]] | None = None,
    ) -> None:
        k = (p, cls, fn)
        if k not in scope_idx:
            scope_idx[k] = len(changed_head_scopes)
            changed_head_scopes.append((p, cls, fn, hunk_ranges))
        elif hunk_ranges is None:
            # Added scope supersedes hunk-filtered modified scope
            changed_head_scopes[scope_idx[k]] = (p, cls, fn, None)

    def record_added(ti: TargetInfo, short_name: str, qual_tail: str) -> None:
        added_by_name[short_name].append(ti)
        if qual_tail != short_name:
            added_by_name[qual_tail].append(ti)

    for fc in changes:
        if fc.old_path and fc.new_path and fc.old_path != fc.new_path:
            old_to_new_path[fc.old_path] = fc.new_path

        path_for_test = fc.new_path or fc.old_path or ""
        test_subsys = _is_test_file(path_for_test, adapter)
        if test_subsys is not None:
            if fc.status == "A" and fc.new_path and fc.new_path in head_graph.snapshot.path_to_sha:
                added_tests.append(
                    TestHit(
                        path=fc.new_path,
                        line=1,
                        symbol=PurePosixPath(fc.new_path).stem,
                        relation="added_test_file",
                        hops=0,
                        subsystem=test_subsys,
                        detail="new test file added in diff",
                    )
                )
            elif fc.status == "M" and fc.old_path and fc.new_path:
                if fc.old_path in base_snap.path_to_sha and fc.new_path in head_graph.snapshot.path_to_sha:
                    bdecl = base_snap.get_decl(fc.old_path)
                    hdecl = head_graph.snapshot.get_decl(fc.new_path)
                    bfns = {f.name for f in bdecl.functions}
                    for hf in hdecl.functions:
                        if hf.name.startswith("test_") and hf.name not in bfns:
                            added_tests.append(
                                TestHit(
                                    path=fc.new_path,
                                    line=hf.start_lineno,
                                    symbol=hf.name,
                                    relation="added_test_func",
                                    hops=0,
                                    subsystem=test_subsys,
                                    detail="new test function added in diff",
                                )
                            )
                    bcls_map = {c.name: {m.symbol_key for m in c.methods} for c in bdecl.classes}
                    for hc in hdecl.classes:
                        bms = bcls_map.get(hc.name, set())
                        for hm in hc.methods:
                            if hm.name.startswith("test_") and hm.symbol_key not in bms:
                                added_tests.append(
                                    TestHit(
                                        path=fc.new_path,
                                        line=hm.start_lineno,
                                        symbol=f"{hc.name}.{hm.symbol_key}",
                                        relation="added_test_func",
                                        hops=0,
                                        subsystem=test_subsys,
                                        detail="new test method added in diff",
                                    )
                                )
            continue

        # 1. Deleted file (`D`)
        if fc.status == "D" and fc.old_path and fc.old_path in base_snap.path_to_sha:
            bdecl = base_snap.get_decl(fc.old_path)
            for fn in bdecl.functions:
                sym = f"{fc.old_path}::{fn.name}"
                deleted.append(DeletedSymbolInfo(fc.old_path, sym, fn.name, None, "function", fn.start_lineno))
                add_target(TargetInfo(sym, fc.old_path, fn.start_lineno, fn.end_lineno, "function", change_kind="deleted"))
            for cls in bdecl.classes:
                csym = f"{fc.old_path}::{cls.name}"
                deleted.append(DeletedSymbolInfo(fc.old_path, csym, cls.name, None, "class", cls.start_lineno))
                add_target(TargetInfo(csym, fc.old_path, cls.start_lineno, cls.end_lineno, "class", change_kind="deleted"))
                for m in cls.methods:
                    msym = f"{fc.old_path}::{cls.name}.{m.symbol_key}"
                    deleted.append(DeletedSymbolInfo(fc.old_path, msym, m.name, cls.name, "method", m.start_lineno))
            continue

        # 2. Pure addition (`A`)
        if fc.status == "A" and fc.new_path and fc.new_path in head_graph.snapshot.path_to_sha:
            hdecl = head_graph.snapshot.get_decl(fc.new_path)
            for fn in hdecl.functions:
                sym = f"{fc.new_path}::{fn.name}"
                ti = TargetInfo(sym, fc.new_path, fn.start_lineno, fn.end_lineno, "function", change_kind="added")
                add_target(ti)
                record_added(ti, fn.name, fn.name)
                add_scope(fc.new_path, None, fn.name)
            for cls in hdecl.classes:
                csym = f"{fc.new_path}::{cls.name}"
                mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(csym)) if csym in head_graph.classes else ()
                ti = TargetInfo(csym, fc.new_path, cls.start_lineno, cls.end_lineno, "class", mro=mro, change_kind="added")
                add_target(ti)
                record_added(ti, cls.name, cls.name)
                for m in cls.methods:
                    msym = f"{fc.new_path}::{cls.name}.{m.symbol_key}"
                    mti = TargetInfo(msym, fc.new_path, m.start_lineno, m.end_lineno, "method", mro=mro, change_kind="added")
                    record_added(mti, m.name, f"{cls.name}.{m.symbol_key}")
                    add_scope(fc.new_path, cls.name, m.symbol_key)
            continue

        # 3. Renamed (`R...`, including zero-hunk `R100`) or Modified (`M`)
        if not fc.old_path or not fc.new_path:
            continue
        if fc.old_path not in base_snap.path_to_sha or fc.new_path not in head_graph.snapshot.path_to_sha:
            continue

        bdecl = base_snap.get_decl(fc.old_path)
        hdecl = head_graph.snapshot.get_decl(fc.new_path)
        is_rename = fc.status.startswith("R") and fc.old_path != fc.new_path

        bfn_map = {f.name: f for f in bdecl.functions}
        hfn_map = {f.name: f for f in hdecl.functions}
        bcls_map = {c.name: c for c in bdecl.classes}
        hcls_map = {c.name: c for c in hdecl.classes}

        if is_rename:
            # Every exported symbol in old_path moved (even with zero text hunks, R100!)
            for fname, bfn in bfn_map.items():
                osym = f"{fc.old_path}::{fname}"
                nsym = f"{fc.new_path}::{fname}" if fname in hfn_map else ""
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path, osym, fname, None, "function", bfn.start_lineno,
                        explicit_new_symbol=nsym, explicit_new_path=fc.new_path if nsym else "",
                    )
                )
                if fname in hfn_map:
                    hfn = hfn_map[fname]
                    ti = TargetInfo(nsym, fc.new_path, hfn.start_lineno, hfn.end_lineno, "function", change_kind="renamed")
                    add_target(ti)
                    record_added(ti, fname, fname)
                    add_scope(fc.new_path, None, fname)
            for cname, bcls in bcls_map.items():
                osym = f"{fc.old_path}::{cname}"
                nsym = f"{fc.new_path}::{cname}" if cname in hcls_map else ""
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path, osym, cname, None, "class", bcls.start_lineno,
                        explicit_new_symbol=nsym, explicit_new_path=fc.new_path if nsym else "",
                    )
                )
                if cname in hcls_map:
                    hcls = hcls_map[cname]
                    mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(nsym)) if nsym in head_graph.classes else ()
                    ti = TargetInfo(nsym, fc.new_path, hcls.start_lineno, hcls.end_lineno, "class", mro=mro, change_kind="renamed")
                    add_target(ti)
                    record_added(ti, cname, cname)
                    hm_map = {m.symbol_key: m for m in hcls.methods}
                    for bm in bcls.methods:
                        if bm.symbol_key not in hm_map:
                            deleted.append(
                                DeletedSymbolInfo(
                                    fc.old_path, f"{fc.old_path}::{cname}.{bm.symbol_key}",
                                    bm.name, cname, "method", bm.start_lineno,
                                )
                            )
                            add_target(
                                TargetInfo(
                                    f"{fc.old_path}::{cname}.{bm.symbol_key}",
                                    fc.old_path, bm.start_lineno, bm.end_lineno, "method", change_kind="deleted",
                                )
                            )

        # Declaration-level additions & deletions (works for both M and R<100)
        for fname, bfn in bfn_map.items():
            if fname not in hfn_map and not is_rename:
                osym = f"{fc.old_path}::{fname}"
                deleted.append(DeletedSymbolInfo(fc.old_path, osym, fname, None, "function", bfn.start_lineno))
                add_target(TargetInfo(osym, fc.old_path, bfn.start_lineno, bfn.end_lineno, "function", change_kind="deleted"))
        for fname, hfn in hfn_map.items():
            if fname not in bfn_map:
                nsym = f"{fc.new_path}::{fname}"
                ti = TargetInfo(nsym, fc.new_path, hfn.start_lineno, hfn.end_lineno, "function", change_kind="added")
                add_target(ti)
                record_added(ti, fname, fname)
                add_scope(fc.new_path, None, fname)

        for cname, bcls in bcls_map.items():
            if cname not in hcls_map:
                if not is_rename:
                    osym = f"{fc.old_path}::{cname}"
                    deleted.append(DeletedSymbolInfo(fc.old_path, osym, cname, None, "class", bcls.start_lineno))
                    add_target(TargetInfo(osym, fc.old_path, bcls.start_lineno, bcls.end_lineno, "class", change_kind="deleted"))
                continue
            hcls = hcls_map[cname]
            bm_map = {m.symbol_key: m for m in bcls.methods}
            hm_map = {m.symbol_key: m for m in hcls.methods}
            ba_map = {a.name: a for a in bcls.class_attrs}
            ha_map = {a.name: a for a in hcls.class_attrs}
            csym_h = f"{fc.new_path}::{cname}"
            mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(csym_h)) if csym_h in head_graph.classes else ()

            for mkey, bm in bm_map.items():
                if mkey not in hm_map:
                    osym = f"{fc.old_path}::{cname}.{mkey}"
                    deleted.append(DeletedSymbolInfo(fc.old_path, osym, bm.name, cname, "method", bm.start_lineno))
                    add_target(TargetInfo(osym, fc.old_path, bm.start_lineno, bm.end_lineno, "method", change_kind="deleted"))
            for mkey, hm in hm_map.items():
                if mkey not in bm_map:
                    nsym = f"{fc.new_path}::{cname}.{mkey}"
                    ti = TargetInfo(nsym, fc.new_path, hm.start_lineno, hm.end_lineno, "method", mro=mro, change_kind="added")
                    add_target(ti)
                    record_added(ti, hm.name, f"{cname}.{mkey}")
                    add_scope(fc.new_path, cname, mkey)
            for aname, ba in ba_map.items():
                if aname not in ha_map:
                    osym = f"{fc.old_path}::{cname}.{aname}"
                    deleted.append(DeletedSymbolInfo(fc.old_path, osym, aname, cname, "class_attr", ba.lineno))
                    add_target(TargetInfo(osym, fc.old_path, ba.lineno, ba.end_lineno, "class_attr", change_kind="deleted"))
            for aname, ha in ha_map.items():
                if aname not in ba_map:
                    nsym = f"{fc.new_path}::{cname}.{aname}"
                    ti = TargetInfo(nsym, fc.new_path, ha.lineno, ha.end_lineno, "class_attr", mro=mro, change_kind="added")
                    add_target(ti)
                    record_added(ti, aname, f"{cname}.{aname}")
            is_sc, sc_kind = head_graph.classify_schema_class(csym_h)
            if is_sc:
                common_b = [a.name for a in bcls.class_attrs if a.name in ha_map]
                common_h = [a.name for a in hcls.class_attrs if a.name in ba_map]
                schema_notes: list[str] = []
                if common_b != common_h:
                    schema_notes.append(f"reordered {sc_kind} fields")
                # Positional structs (`array_like=True` / `NamedTuple`) shift all following slot indices
                # whenever a new field is inserted before any surviving existing field.
                if "array_like=True" in sc_kind or sc_kind == "NamedTuple":
                    surviving_indices = [idx for idx, a in enumerate(hcls.class_attrs) if a.name in ba_map]
                    if surviving_indices:
                        last_existing_idx = max(surviving_indices)
                        non_tail = [
                            a.name
                            for idx, a in enumerate(hcls.class_attrs)
                            if a.name not in ba_map and idx < last_existing_idx
                        ]
                        if non_tail:
                            shown = ", ".join(non_tail[:3]) + (f" +{len(non_tail) - 3}" if len(non_tail) > 3 else "")
                            schema_notes.append(f"non-tail field insertion in {sc_kind} ({shown})")
                if schema_notes:
                    add_target(
                        TargetInfo(
                            csym_h,
                            fc.new_path,
                            hcls.start_lineno,
                            hcls.end_lineno,
                            "class",
                            mro=mro,
                            change_kind="modified",
                            sig_change="; ".join(schema_notes),
                        )
                    )

        for cname, hcls in hcls_map.items():
            if cname not in bcls_map:
                csym = f"{fc.new_path}::{cname}"
                mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(csym)) if csym in head_graph.classes else ()
                ti = TargetInfo(csym, fc.new_path, hcls.start_lineno, hcls.end_lineno, "class", mro=mro, change_kind="added")
                add_target(ti)
                record_added(ti, cname, cname)
                for m in hcls.methods:
                    add_scope(fc.new_path, cname, m.symbol_key)

        # Hunk-to-symbol mapping on surviving declarations (decorator-inclusive spans!)
        matched_new_hunks: set[int] = set()
        for fn in hdecl.functions:
            if fn.name not in bfn_map:
                continue
            for idx, (rs, re_) in enumerate(fc.new_ranges):
                if fn.start_lineno <= re_ and rs <= fn.end_lineno:
                    matched_new_hunks.add(idx)
                    sym = f"{fc.new_path}::{fn.name}"
                    bfn_prev = bfn_map[fn.name]
                    sc = _diff_param_sig(bfn_prev.param_defaults, fn.param_defaults)
                    sd = _diff_param_specs(bfn_prev.params, fn.params, is_bound_method=False)
                    hunks = _overlapping_hunks(fn.start_lineno, fn.end_lineno, fc.new_ranges)
                    add_target(TargetInfo(sym, fc.new_path, fn.start_lineno, fn.end_lineno, "function", change_kind="modified", sig_change=sc, sig_diff=sd, modified_hunks=hunks))
                    add_scope(fc.new_path, None, fn.name, fc.new_ranges)

        for cls in hdecl.classes:
            if cls.name not in bcls_map:
                continue
            csym = f"{fc.new_path}::{cls.name}"
            mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(csym)) if csym in head_graph.classes else ()
            bm_dict = {m.symbol_key: m for m in bcls_map[cls.name].methods}
            ba_map = {a.name for a in bcls_map[cls.name].class_attrs}
            cls_member_hunks: set[int] = set()

            for m in cls.methods:
                for idx, (rs, re_) in enumerate(fc.new_ranges):
                    if m.start_lineno <= re_ and rs <= m.end_lineno:
                        matched_new_hunks.add(idx)
                        cls_member_hunks.add(idx)
                        if m.symbol_key in bm_dict:
                            sym = f"{fc.new_path}::{cls.name}.{m.symbol_key}"
                            bm_prev = bm_dict[m.symbol_key]
                            sc = _diff_param_sig(bm_prev.param_defaults, m.param_defaults)
                            sd = _diff_param_specs(bm_prev.params, m.params, is_bound_method=not m.is_static)
                            hunks = _overlapping_hunks(m.start_lineno, m.end_lineno, fc.new_ranges)
                            add_target(TargetInfo(sym, fc.new_path, m.start_lineno, m.end_lineno, "method", mro=mro, change_kind="modified", sig_change=sc, sig_diff=sd, modified_hunks=hunks))
                            add_scope(fc.new_path, cls.name, m.symbol_key, fc.new_ranges)
            for a in cls.class_attrs:
                for idx, (rs, re_) in enumerate(fc.new_ranges):
                    if a.lineno <= re_ and rs <= a.end_lineno:
                        matched_new_hunks.add(idx)
                        cls_member_hunks.add(idx)
                        if a.name in ba_map:
                            sym = f"{fc.new_path}::{cls.name}.{a.name}"
                            hunks = _overlapping_hunks(a.lineno, a.end_lineno, fc.new_ranges)
                            add_target(TargetInfo(sym, fc.new_path, a.lineno, a.end_lineno, "class_attr", mro=mro, change_kind="modified", modified_hunks=hunks))

            # Class header/decorator/base change outside methods/attrs
            for idx, (rs, re_) in enumerate(fc.new_ranges):
                if idx not in cls_member_hunks and cls.start_lineno <= re_ and rs <= cls.end_lineno:
                    matched_new_hunks.add(idx)
                    hunks = _overlapping_hunks(cls.start_lineno, cls.end_lineno, fc.new_ranges)
                    add_target(TargetInfo(csym, fc.new_path, cls.start_lineno, cls.end_lineno, "class", mro=mro, change_kind="modified", modified_hunks=hunks))

        # Also map pure-deletion hunks (old_ranges) inside surviving methods/functions
        for bfn in bdecl.functions:
            if bfn.name in hfn_map and _ranges_overlap(bfn.start_lineno, bfn.end_lineno, fc.old_ranges):
                hfn = hfn_map[bfn.name]
                sym = f"{fc.new_path}::{hfn.name}"
                sc = _diff_param_sig(bfn.param_defaults, hfn.param_defaults)
                sd = _diff_param_specs(bfn.params, hfn.params, is_bound_method=False)
                hunks = _overlapping_hunks(hfn.start_lineno, hfn.end_lineno, fc.new_ranges)
                add_target(TargetInfo(sym, fc.new_path, hfn.start_lineno, hfn.end_lineno, "function", change_kind="modified", sig_change=sc, sig_diff=sd, modified_hunks=hunks))
                add_scope(fc.new_path, None, hfn.name, fc.new_ranges or [(hfn.start_lineno, hfn.end_lineno)])
        for bcls in bdecl.classes:
            if bcls.name not in hcls_map:
                continue
            hcls = hcls_map[bcls.name]
            hm_map = {m.symbol_key: m for m in hcls.methods}
            csym = f"{fc.new_path}::{hcls.name}"
            mro = tuple(x.split("::", 1)[1] for x in head_graph.get_mro(csym)) if csym in head_graph.classes else ()
            for bm in bcls.methods:
                if bm.symbol_key in hm_map and _ranges_overlap(bm.start_lineno, bm.end_lineno, fc.old_ranges):
                    hm = hm_map[bm.symbol_key]
                    sym = f"{fc.new_path}::{hcls.name}.{hm.symbol_key}"
                    sc = _diff_param_sig(bm.param_defaults, hm.param_defaults)
                    sd = _diff_param_specs(bm.params, hm.params, is_bound_method=not hm.is_static)
                    hunks = _overlapping_hunks(hm.start_lineno, hm.end_lineno, fc.new_ranges)
                    add_target(TargetInfo(sym, fc.new_path, hm.start_lineno, hm.end_lineno, "method", mro=mro, change_kind="modified", sig_change=sc, sig_diff=sd, modified_hunks=hunks))
                    add_scope(fc.new_path, hcls.name, hm.symbol_key, fc.new_ranges or [(hm.start_lineno, hm.end_lineno)])

        # Module-level fallback ONLY for unmatched non-import hunks
        imp_lines = _import_lines_of(hdecl)
        unmatched_non_import: list[tuple[int, int]] = []
        for idx, (rs, re_) in enumerate(fc.new_ranges):
            if idx in matched_new_hunks:
                continue
            if all(ln in imp_lines for ln in range(rs, min(re_ + 1, rs + 200))):
                continue
            unmatched_non_import.append((rs, re_))
        if unmatched_non_import:
            rs, re_ = unmatched_non_import[0]
            add_target(
                TargetInfo(
                    symbol=f"{fc.new_path}::<module>",
                    path=fc.new_path,
                    line=rs,
                    end_line=re_,
                    granularity="module",
                    change_kind="modified",
                    fallback_reason="top-level module statement changed outside class/function definitions",
                )
            )

    return targets, deleted, added_by_name, added_tests, changed_head_scopes, old_to_new_path


def _class_writes_self_attr_in_init(
    graph: SnapshotGraph,
    cls_id: str,
    attr_name: str,
) -> bool:
    if cls_id not in graph.classes:
        return False
    mro = graph.get_mro(cls_id)
    paths = {graph.classes[c].path for c in mro if c in graph.classes}
    bodies = graph.snapshot.get_bodies(paths)
    for anc in mro:
        cnode = graph.classes.get(anc)
        if not cnode:
            continue
        bf = bodies.get(cnode.path)
        init_sc = graph._find_scope(bf, cnode.decl.name, "__init__")
        if init_sc and any(w.attr_name == attr_name for w in init_sc.self_attr_writes):
            return True
    return False


def _classify_migrations(
    deleted_symbols: list[DeletedSymbolInfo],
    added_by_name: dict[str, list[TargetInfo]],
    old_to_new_path: dict[str, str],
    base_graph: SnapshotGraph,
    head_graph: SnapshotGraph,
) -> list[MigrationItem]:
    """Five-state migration classification for all deleted/moved/renamed symbols."""
    items: list[MigrationItem] = []
    seen: set[tuple[str, str, int, str]] = set()

    for ds in deleted_symbols:
        # Resolve destination symbol if moved/renamed
        new_sym = ds.explicit_new_symbol
        new_path = ds.explicit_new_path
        if not new_sym:
            qual_key = f"{ds.owner_cls}.{ds.short_name}" if ds.owner_cls else ds.short_name
            cands = added_by_name.get(qual_key) or added_by_name.get(ds.short_name) or []
            if cands:
                # Prefer same granularity or function/method match (e.g. staticmethod moved to top-level function)
                new_sym = cands[0].symbol
                new_path = cands[0].path

        # Special case: class_attr deleted from class body but initialized unconditionally on `self` in `__init__`
        if ds.granularity == "class_attr" and ds.owner_cls:
            head_cls_id = f"{old_to_new_path.get(ds.old_path, ds.old_path)}::{ds.owner_cls}"
            if _class_writes_self_attr_in_init(head_graph, head_cls_id, ds.short_name):
                continue

        # Detect surviving module-level re-export in `ds.old_path` (e.g. `from new_mod import moved_sym`)
        if new_sym and ds.old_path in head_graph.snapshot.path_to_sha and ds.old_path != new_path:
            old_hdecl = head_graph.snapshot.get_decl(ds.old_path)
            for imp in old_hdecl.imports:
                if imp.kind == "from" and imp.name == ds.short_name:
                    res = head_graph.resolve_name_in_module(ds.old_path, imp.alias)
                    if new_sym in res:
                        note = (
                            f"module-scope re-export in `{ds.old_path}:{imp.lineno}` (NOT bound on class `{ds.owner_cls}`)"
                            if ds.granularity == "method" and ds.owner_cls
                            else f"module-scope re-export in `{ds.old_path}:{imp.lineno}` preserving imports of `{ds.short_name}`"
                        )
                        key = (ds.old_symbol, ds.old_path, imp.lineno, "reexported_at_module")
                        if key not in seen:
                            seen.add(key)
                            items.append(
                                MigrationItem(
                                    old_symbol=ds.old_symbol,
                                    new_symbol=new_sym,
                                    caller_path=ds.old_path,
                                    caller_line=imp.lineno,
                                    caller_symbol=ds.short_name,
                                    state="migrated_via_reexport",
                                    detail=note,
                                    is_test=(head_graph.adapter.classify_test_subsystem(ds.old_path) is not None),
                                )
                            )
                        break

        # Query base_graph for ALL callers / importers of ds.old_symbol
        try:
            base_rep = base_graph.analyze_symbol(ds.old_symbol)
        except (KeyError, ValueError):
            continue

        base_callers: list[tuple[str, int, str, str]] = []
        seen_c: set[tuple[str, str]] = set()
        for ev in base_rep.facts_current_context + base_rep.facts_external:
            if ev.relation in ("registry_entry",):
                continue
            # For deleted methods/class_attrs, inheriting the owner class does NOT mean the subclass referenced that method
            if ds.granularity in ("method", "class_attr") and ev.relation in ("inherits_unmodified", "alias"):
                continue
            if (ev.path, ev.symbol) not in seen_c:
                seen_c.add((ev.path, ev.symbol))
                base_callers.append((ev.path, ev.line, ev.symbol, ev.relation))
        for th in base_rep.tests_direct:
            if ds.granularity in ("method", "class_attr") and th.relation == "import_ref":
                continue
            if (th.path, th.symbol) not in seen_c:
                seen_c.add((th.path, th.symbol))
                base_callers.append((th.path, th.line, th.symbol, th.relation))

        # Also check direct importers of `old_mod` importing `ds.short_name` in base_graph
        old_mod = base_graph.path_to_mod.get(ds.old_path, "")
        if ds.granularity in ("function", "class") and old_mod:
            for imp_path in sorted(base_graph.reverse_module_importers.get(old_mod, ())):
                if imp_path == ds.old_path:
                    continue
                idecl = base_graph.snapshot.get_decl(imp_path)
                for imp in idecl.imports:
                    if imp.kind == "from" and imp.name == ds.short_name:
                        res = base_graph.resolve_name_in_module(imp_path, imp.alias)
                        if ds.old_symbol in res and (imp_path, imp.alias) not in seen_c:
                            seen_c.add((imp_path, imp.alias))
                            base_callers.append((imp_path, imp.lineno, imp.alias, "import"))

        # Classify each base caller against `head_graph`
        for c_path, c_line, c_sym, _ in base_callers:
            # Skip self-references inside the old file when the old file was deleted or renamed away
            if c_path == ds.old_path and ds.old_path not in head_graph.snapshot.path_to_sha:
                continue

            head_c_path = old_to_new_path.get(c_path, c_path)
            if head_c_path not in head_graph.snapshot.path_to_sha:
                key = (ds.old_symbol, c_path, c_line, "caller_deleted")
                if key not in seen:
                    seen.add(key)
                    items.append(
                        MigrationItem(
                            old_symbol=ds.old_symbol,
                            new_symbol=new_sym,
                            caller_path=c_path,
                            caller_line=c_line,
                            caller_symbol=c_sym,
                            state="caller_deleted",
                            detail="caller file deleted in head",
                            snapshot="base",
                            is_test=(head_graph.adapter.classify_test_subsystem(c_path) is not None),
                        )
                    )
                continue

            # Skip self-file re-export import inside surviving old_path
            if head_c_path == ds.old_path and new_path and head_c_path != new_path:
                # Only skip if the caller doesn't still reference the deleted class method on the class!
                if ds.granularity in ("function", "class"):
                    continue

            h_tokens = head_graph.snapshot.get_tokens(head_c_path)
            h_decl = head_graph.snapshot.get_decl(head_c_path)
            h_body = head_graph.snapshot.get_bodies({head_c_path}).get(head_c_path)

            state: str
            detail: str
            mig_snapshot: str = "head"

            if ds.granularity in ("method", "class_attr") and ds.owner_cls:
                # Check if caller in head still references `short_name` at all
                if ds.short_name not in h_tokens:
                    state = "ref_removed"
                    detail = f"no longer references `{ds.short_name}` in head"
                    mig_snapshot = "base"
                else:
                    # Does head still have a reference to `<OwnerCls>.<short_name>` (call or attr ref)?
                    still_cls_ref = False
                    ref_line = c_line
                    if h_body:
                        for sc in h_body.scopes:
                            loc_aliases = {lt.var_name: lt.type_expr for lt in sc.local_types if lt.origin == "alias"}
                            for cf in sc.calls:
                                if cf.callee_kind == "attr" and cf.attr_name == ds.short_name:
                                    rtypes = head_graph._resolve_scope_local_type(head_c_path, sc, cf.receiver_expr, f"{head_c_path}::{sc.owner_class}" if sc.owner_class else None)
                                    if any(rc.endswith(f"::{ds.owner_cls}") for rc, _ in rtypes) or cf.receiver_expr.endswith(ds.owner_cls):
                                        still_cls_ref = True
                                        ref_line = cf.lineno
                                        break
                            if not still_cls_ref:
                                for vr in sc.value_refs:
                                    if vr.kind == "attr" and vr.name == ds.short_name:
                                        rtypes = head_graph._resolve_scope_local_type(head_c_path, sc, vr.receiver_expr, f"{head_c_path}::{sc.owner_class}" if sc.owner_class else None)
                                        if any(rc.endswith(f"::{ds.owner_cls}") for rc, _ in rtypes) or vr.receiver_expr.endswith(ds.owner_cls):
                                            still_cls_ref = True
                                            ref_line = vr.lineno
                                            break
                            if still_cls_ref:
                                break
                    if still_cls_ref:
                        head_cls_id = f"{old_to_new_path.get(ds.old_path, ds.old_path)}::{ds.owner_cls}"
                        still_on_cls = False
                        if head_cls_id in head_graph.classes:
                            for anc in head_graph.get_mro(head_cls_id):
                                if ds.granularity == "method" and head_graph.class_defines_method(anc, ds.short_name):
                                    still_on_cls = True
                                    break
                                if ds.granularity == "class_attr":
                                    anode = head_graph.classes.get(anc)
                                    if anode and any(a.name == ds.short_name for a in anode.decl.class_attrs):
                                        still_on_cls = True
                                        break
                        if still_on_cls:
                            state = "migrated_via_reexport"
                            detail = f"`{ds.owner_cls}.{ds.short_name}` still resolved via class MRO"
                        else:
                            state = "stale_reference"
                            moved_hint = f" (moved to `{new_sym}`)" if new_sym else ""
                            detail = f"still accesses `{ds.owner_cls}.{ds.short_name}` which no longer exists on `{ds.owner_cls}`{moved_hint}"
                        c_line = ref_line
                    else:
                        # Check if caller now imports/calls the moved top-level function/symbol directly or via re-export
                        resolved_new = head_graph.resolve_name_in_module(head_c_path, ds.short_name)
                        if new_sym and new_sym in resolved_new:
                            imported_via_old = any(
                                imp.kind == "from" and imp.module.endswith(old_mod.split(".")[-1]) and imp.name == ds.short_name
                                for imp in h_decl.imports
                            )
                            state = "migrated_via_reexport" if imported_via_old else "migrated_direct"
                            detail = f"now resolves `{ds.short_name}` -> `{new_sym}`"
                        else:
                            state = "ref_removed"
                            detail = f"no longer accesses `{ds.owner_cls}.{ds.short_name}`"
                            mig_snapshot = "base"
            else:
                # Top-level function or class deleted/moved/renamed
                new_mod = head_graph.path_to_mod.get(new_path, "") if new_path else ""
                # Collect both top-level and local imports in head_c_path
                all_head_imps = list(h_decl.imports)
                if h_body:
                    for sc in h_body.scopes:
                        all_head_imps.extend(sc.local_imports)

                matching_imps = [
                    imp for imp in all_head_imps
                    if (imp.kind == "from" and imp.name == ds.short_name)
                    or (imp.kind == "import" and old_mod and (imp.module == old_mod or imp.module.endswith("." + old_mod.split(".")[-1])))
                ]
                cur_mod = head_graph.path_to_mod.get(head_c_path, "")
                is_pkg = head_c_path.endswith("/__init__.py")

                if not matching_imps:
                    if ds.short_name not in h_tokens:
                        state = "ref_removed"
                        detail = f"removed import/reference to `{ds.short_name}`"
                        mig_snapshot = "base"
                    else:
                        # Check if star-imported or resolved via another alias
                        res = head_graph.resolve_name_in_module(head_c_path, ds.short_name)
                        if new_sym and new_sym in res:
                            state = "migrated_via_reexport"
                            detail = f"resolves `{ds.short_name}` -> `{new_sym}` via re-export/star import"
                        elif res:
                            state = "migrated_direct"
                            detail = f"resolves `{ds.short_name}` -> `{res[0]}`"
                        else:
                            state = "stale_reference"
                            detail = f"references `{ds.short_name}` in head without valid import/binding"
                else:
                    # Check where the head import points
                    resolved_targets: list[str] = []
                    via_old_mod = False
                    via_new_mod = False
                    imp_line = matching_imps[0].lineno
                    for imp in matching_imps:
                        from hamlets.core.graph import _resolve_relative_module

                        tmod = _resolve_relative_module(cur_mod, is_pkg, imp.module, imp.level)
                        if tmod == old_mod:
                            via_old_mod = True
                        if new_mod and tmod == new_mod:
                            via_new_mod = True
                        if imp.kind == "from":
                            res = head_graph.resolve_name_in_module(head_c_path, imp.alias, (imp,) if imp.is_local else ())
                            resolved_targets.extend(res)
                        elif imp.kind == "import":
                            tpath = head_graph.mod_to_path.get(tmod)
                            if tpath:
                                resolved_targets.extend(head_graph._module_exports(tpath, ds.short_name, set()))

                    if resolved_targets:
                        if via_new_mod and not via_old_mod:
                            state = "migrated_direct"
                            detail = f"updated import directly to `{new_mod}` -> `{resolved_targets[0]}`"
                        elif via_old_mod:
                            state = "migrated_via_reexport"
                            detail = f"imports via surviving re-export in `{old_mod}` -> `{resolved_targets[0]}`"
                        else:
                            # Imported via package __init__.py re-export
                            state = "migrated_via_reexport"
                            detail = f"resolves via re-export -> `{resolved_targets[0]}`"
                    else:
                        state = "stale_reference"
                        moved_hint = f" (moved to `{new_sym}`)" if new_sym else ""
                        detail = f"import of `{ds.short_name}` from `{old_mod}` no longer resolves in head{moved_hint}"
                    c_line = imp_line

            key = (ds.old_symbol, head_c_path, c_line, state)
            if key not in seen:
                seen.add(key)
                items.append(
                    MigrationItem(
                        old_symbol=ds.old_symbol,
                        new_symbol=new_sym,
                        caller_path=c_path if mig_snapshot == "base" else head_c_path,
                        caller_line=c_line,
                        caller_symbol=c_sym,
                        state=state,
                        detail=detail,
                        snapshot=mig_snapshot,
                        is_test=(
                            head_graph.adapter.classify_test_subsystem(
                                c_path if mig_snapshot == "base" else head_c_path
                            )
                            is not None
                        ),
                    )
                )

    return items


def _extract_guard_chains(
    head_graph: SnapshotGraph,
    changed_head_scopes: list[tuple[str, str | None, str | None, list[tuple[int, int]] | None]],
    targets: list[TargetInfo],
    context: dict[str, str],
    adapter: RepoConventions | None,
) -> tuple[list[GuardChainItem], list[UnresolvedItem]]:
    """Trace cross-method guard chains, same-class unique-writer `self._attr` flow, and vars/getattr reflections."""
    items: list[GuardChainItem] = []
    unresolved: list[UnresolvedItem] = []
    seen_items: set[tuple[str, int, str, str]] = set()
    visited_scopes: set[tuple[str, str | None, str | None]] = set()
    seen_reflected: set[tuple[str, str]] = set()

    def cat_and_ctx(expr: str, kind: str) -> tuple[str, str]:
        if adapter is not None:
            cat = adapter.classify_guard_category(expr, kind)
            cs = adapter.evaluate_guard_context(expr, cat, context)
            return cat, cs
        return "other_runtime", ""

    def emit(item: GuardChainItem) -> None:
        k = (item.path, item.line, item.kind, item.expr)
        if k not in seen_items:
            seen_items.add(k)
            items.append(item)

    # Queue entries: (path, cls_name, func_key, depth, via_label, hunk_ranges_filter)
    # For modified scopes at depth=0, restrict initial seeds to lines overlapping diff hunks (+/-2 lines)
    # so large modified functions (like `_tokenize_one_request`) never leak unrelated legacy guards/getattrs.
    q: deque[tuple[str, str | None, str | None, int, str, list[tuple[int, int]] | None]] = deque()
    for p, cls, fn, hranges in changed_head_scopes:
        q.append((p, cls, fn, 0, "", hranges))

    # Cache loaded bodies lazily
    bodies_cache: dict[str, Any] = {}

    def get_body(path: str) -> Any:
        if path not in bodies_cache and path in head_graph.snapshot.path_to_sha:
            bodies_cache.update(head_graph.snapshot.get_bodies({path}))
        return bodies_cache.get(path)

    def find_scope_in_file(path: str, cls_name: str | None, func_key: str | None) -> ScopeBodyFacts | None:
        bf = get_body(path)
        if not bf:
            return None
        for sc in bf.scopes:
            if sc.owner_class == cls_name and (
                sc.owner_func == func_key or (sc.owner_func and func_key and sc.owner_func.split("#", 1)[0] == func_key)
            ):
                return sc
        return None

    def collect_class_attr_writers(path: str, cls_name: str, attr_name: str) -> list[tuple[str, SelfAttrWriteFact]]:
        bf = get_body(path)
        writers: list[tuple[str, SelfAttrWriteFact]] = []
        if not bf:
            return writers
        for sc in bf.scopes:
            if sc.owner_class == cls_name and sc.owner_func:
                for w in sc.self_attr_writes:
                    if w.attr_name == attr_name:
                        writers.append((sc.owner_func, w))
        return writers

    def expand_helper(path: str, cls_name: str | None, scope: ScopeBodyFacts, helper_expr: str, depth: int, via: str) -> None:
        if depth >= 3:
            return
        if helper_expr.startswith("self.") and cls_name:
            mname = helper_expr[len("self.") :]
            if "." in mname:
                return
            cid = f"{path}::{cls_name}"
            if cid in head_graph.classes:
                for anc in head_graph.get_mro(cid):
                    mdecl = head_graph.class_defines_method(anc, mname)
                    if mdecl:
                        ap, ac = anc.split("::", 1)
                        q.append((ap, ac, mdecl.symbol_key, depth + 1, via, None))
                        return
        else:
            res = head_graph.resolve_name_in_module(path, helper_expr, scope.local_imports)
            for sym_id in res:
                if sym_id in head_graph.functions:
                    fp, fn = sym_id.split("::", 1)
                    q.append((fp, None, fn, depth + 1, via, None))

    def _in_hunk(start_ln: int, end_ln: int, hranges: list[tuple[int, int]] | None, pad: int = 2) -> bool:
        if hranges is None:
            return True
        return any((rs - pad) <= end_ln and start_ln <= (re_ + pad) for rs, re_ in hranges)

    while q:
        path, cls_name, func_key, depth, via, hranges = q.popleft()
        skey = (path, cls_name, func_key)
        if skey in visited_scopes:
            continue
        visited_scopes.add(skey)

        scope = find_scope_in_file(path, cls_name, func_key)
        if not scope:
            continue

        sym_label = f"{cls_name}.{func_key}" if cls_name and func_key else (func_key or "<module>")

        # 1. Record guard predicates in this scope (hunk-scoped when depth==0 on a modified function)
        for g in scope.guards:
            if not _in_hunk(g.lineno, g.end_lineno, hranges):
                continue
            cat, cs = cat_and_ctx(g.expr, g.kind)
            emit(
                GuardChainItem(
                    path=path,
                    line=g.lineno,
                    symbol=sym_label,
                    kind=g.kind,
                    expr=g.expr,
                    category=cat,
                    inheriting=None,
                    via=via,
                    context_status=cs,
                )
            )
            # Follow 1-hop predicate helpers
            for hc in g.helper_calls:
                expand_helper(path, cls_name, scope, hc, depth, f"{sym_label} -> {hc}")

            # Follow same-class unique-writer `self.<attr>` write -> read link
            if cls_name:
                for sattr in g.self_attr_reads:
                    writers = collect_class_attr_writers(path, cls_name, sattr)
                    if len(writers) == 1:
                        w_meth, w_fact = writers[0]
                        w_cat, w_cs = cat_and_ctx(f"self.{sattr} = {w_fact.rhs_expr}", "attr_write_link")
                        emit(
                            GuardChainItem(
                                path=path,
                                line=w_fact.lineno,
                                symbol=f"{cls_name}.{w_meth}",
                                kind="attr_write_link",
                                expr=f"self.{sattr} = {w_fact.rhs_expr}",
                                category=w_cat,
                                inheriting=None,
                                via=f"unique writer for `{sym_label}`",
                                context_status=w_cs,
                            )
                        )
                        for rhc in w_fact.rhs_calls:
                            expand_helper(path, cls_name, scope, rhc, depth, f"self.{sattr} writer {cls_name}.{w_meth} -> {rhc}")
                    elif len({wm for wm, _ in writers}) >= 2:
                        # Multiple distinct writing methods -> stay unresolved, never guess!
                        unresolved.append(
                            UnresolvedItem(
                                kind="multi_writer_attr",
                                path=path,
                                line=g.lineno,
                                reason=f"`self.{sattr}` is written in {len({wm for wm, _ in writers})} distinct methods on `{cls_name}`; guard flow cannot prove a single writer.",
                            )
                        )

        # 2. If this scope calls a same-class helper inside a `self._attr = self._helper()` write directly (changed writer scope!)
        if cls_name and depth == 0:
            for w in scope.self_attr_writes:
                if not _in_hunk(w.lineno, w.lineno, hranges):
                    continue
                for rhc in w.rhs_calls:
                    if rhc.startswith("self.") and any(
                        tok in rhc.lower() for tok in ("resolve", "support", "can_", "is_", "check", "has_")
                    ):
                        expand_helper(path, cls_name, scope, rhc, depth, f"{sym_label} writes self.{w.attr_name}")

        # 3. Record reflected class-attribute checks (`vars(cls).get(...)` non-inheriting vs `getattr(cls, ...)` inheriting)
        for de in scope.dynamic_events:
            if not _in_hunk(de.lineno, de.lineno, hranges):
                continue
            if de.kind in ("vars_get", "getattr") and de.attr_literal:
                inh = de.kind == "getattr"
                cat, cs = cat_and_ctx(de.raw_expr, de.kind)
                if cat == "other_runtime" and (de.kind == "vars_get" or "cls" in de.target_expr.lower()):
                    cat = "model_capability"
                emit(
                    GuardChainItem(
                        path=path,
                        line=de.lineno,
                        symbol=sym_label,
                        kind=de.kind,
                        expr=de.raw_expr,
                        category=cat,
                        inheriting=inh,
                        via=via,
                        context_status=cs,
                    )
                )
                rkey = (de.kind, de.attr_literal)
                _GENERIC_ATTRS = frozenset(
                    {"weight", "bias", "config", "dtype", "device", "shape", "name", "value", "data", "scale", "forward"}
                )
                if rkey not in seen_reflected and (de.kind == "vars_get" or de.attr_literal not in _GENERIC_ATTRS):
                    seen_reflected.add(rkey)
                    # Find all classes directly declaring this class attribute
                    for cid, cnode in sorted(head_graph.classes.items()):
                        for cattr in cnode.decl.class_attrs:
                            if cattr.name == de.attr_literal:
                                _, d_cs = cat_and_ctx(f"{cnode.decl.name}.{cattr.name} = {cattr.value_repr}", "model_capability")
                                emit(
                                    GuardChainItem(
                                        path=cnode.path,
                                        line=cattr.lineno,
                                        symbol=f"{cnode.decl.name}.{cattr.name}",
                                        kind="class_attr_decl",
                                        expr=f"{cnode.decl.name}.{cattr.name} = {cattr.value_repr}",
                                        category="model_capability",
                                        inheriting=inh,
                                        via=f"matched by {'non-inheriting vars().get' if not inh else 'inheriting getattr'} in {sym_label}",
                                        context_status=d_cs,
                                    )
                                )

    # 4. Also surface class-body lock/attribute sibling guards when a `class_attr` was deleted/modified (e.g. `_lifecycle_lock`)
    for t in targets:
        if t.granularity == "class_attr" and "." in t.symbol.split("::", 1)[-1]:
            cls_name, attr_name = t.symbol.split("::", 1)[1].split(".", 1)
            head_path = t.path if t.path in head_graph.snapshot.path_to_sha else None
            if head_path:
                bf = get_body(head_path)
                if bf:
                    for sc in bf.scopes:
                        if sc.owner_class == cls_name and sc.owner_func:
                            for g in sc.guards:
                                if attr_name in g.expr or attr_name in g.self_attr_reads:
                                    cat, cs = cat_and_ctx(g.expr, g.kind)
                                    emit(
                                        GuardChainItem(
                                            path=head_path,
                                            line=g.lineno,
                                            symbol=f"{cls_name}.{sc.owner_func}",
                                            kind=g.kind,
                                            expr=g.expr,
                                            category=cat,
                                            inheriting=None,
                                            via=f"uses `{cls_name}.{attr_name}`",
                                            context_status=cs,
                                        )
                                    )

    return items, unresolved


def _matches_path_prefixes(path: str, prefixes: tuple[str, ...]) -> bool:
    if not prefixes:
        return True
    norm_p = path.lstrip("./")
    for raw in prefixes:
        pref = raw.strip().lstrip("./")
        if not pref:
            continue
        if norm_p == pref or norm_p.startswith(pref.rstrip("/") + "/") or f"/{pref.rstrip('/')}/" in f"/{norm_p}/":
            return True
    return False


def analyze_diff(
    repo: str | Path,
    *,
    base: str = "HEAD",
    head: str | None = None,
    diff_mode: str = "exact",
    adapter: RepoConventions | None = None,
    context: dict[str, str] | None = None,
    max_hops: int = 4,
    cache_path: Path | None = None,
    exhaustive: bool = False,
    max_targets: int | None = None,
    path_prefixes: tuple[str, ...] = (),
    _cache: BlobAstCache | None = None,
    _head_graph: SnapshotGraph | None = None,
    _reuse_snapshot: SourceSnapshot | None = None,
) -> ImpactReport:
    """Run dual-snapshot Git diff impact, 5-state migration, and cross-method guard chain analysis."""
    t0 = time.monotonic()
    repo_path = Path(repo).resolve()
    ctx = context or {}
    effective_base, effective_head = resolve_diff_revisions(repo_path, base, head, diff_mode)
    changes = parse_git_diff(repo_path, effective_base, effective_head)

    owns_cache = _cache is None
    cache = _cache if _cache is not None else BlobAstCache(cache_path)
    try:
        t_snap = time.monotonic()
        if _head_graph is not None and (
            (
                effective_head is not None
                and _head_graph.snapshot.rev is not None
                and _head_graph.snapshot.resolved_sha == effective_head
            )
            or (effective_head is None and _head_graph.snapshot.rev is None)
        ):
            _head_graph.ensure_full_impact_graph()
            head_graph = _head_graph
            head_snap = _head_graph.snapshot
        else:
            head_snap = (
                SourceSnapshot.from_git_rev(repo_path, effective_head, cache, reuse_from=_reuse_snapshot)
                if effective_head
                else SourceSnapshot.from_worktree(repo_path, cache, reuse_from=_reuse_snapshot)
            )
            head_graph = None
        # Share immutable SHA-addressed decls/tokens from head_snap for all unchanged blobs
        base_snap = SourceSnapshot.from_git_rev(repo_path, effective_base, cache, reuse_from=head_snap)
        snap_ms = round((time.monotonic() - t_snap) * 1000.0, 2)

        if head_graph is None:
            head_graph = SnapshotGraph(head_snap, adapter=adapter)

        (
            targets,
            deleted_symbols,
            added_by_name,
            added_tests,
            changed_head_scopes,
            old_to_new_path,
        ) = _extract_changed_symbols(changes, base_snap, head_graph, adapter)

        # 1. 5-state migration classification for all deleted/moved/renamed symbols
        # Build base_graph lazily ONLY when deleted/moved/renamed symbols actually exist.
        base_graph: SnapshotGraph | None = None
        if deleted_symbols:
            base_graph = SnapshotGraph(base_snap, adapter=adapter)
            migrations = _classify_migrations(
                deleted_symbols, added_by_name, old_to_new_path, base_graph, head_graph
            )
        else:
            migrations = []

        # Optional subsystem slicing (`--path`): keep full migration resolution above, then narrow queried targets
        if path_prefixes:
            targets = [t for t in targets if _matches_path_prefixes(t.path, path_prefixes)]
            deleted_symbols = [ds for ds in deleted_symbols if _matches_path_prefixes(ds.old_path, path_prefixes)]
            changed_head_scopes = [sc for sc in changed_head_scopes if _matches_path_prefixes(sc[0], path_prefixes)]
            target_old_syms = {ds.old_symbol for ds in deleted_symbols}
            migrations = [m for m in migrations if m.old_symbol in target_old_syms]

        # 2. Cross-method guard chains & reflected attribute checks
        guard_chains, guard_unresolved = _extract_guard_chains(
            head_graph, changed_head_scopes, targets, ctx, adapter
        )

        # 3. Reverse impact analysis across surviving/modified/added targets on head_graph
        facts_current: list[EvidenceItem] = []
        facts_external: list[EvidenceItem] = []
        excluded: list[EvidenceItem] = []
        unresolved: list[UnresolvedItem] = list(guard_unresolved)
        direct_tests: list[TestHit] = []
        seen_fc: set[tuple[str, int, str, str, str]] = set()
        seen_fe: set[tuple[str, int, str, str, str]] = set()
        seen_ex: set[tuple[str, int, str, str, str]] = set()
        seen_dt: set[tuple[str, int, str]] = set()

        # Build exclusion set of diff-added tests (never mix into pre-existing direct_tests!)
        added_test_files = {t.path for t in added_tests if t.relation == "added_test_file"}
        added_test_syms = {(t.path, t.symbol) for t in added_tests if t.relation == "added_test_func"}

        # Query targets that exist in head_graph (prioritize sig_change / renamed / modified ahead of added)
        queryable = [
            t for t in targets
            if t.granularity != "module" and t.change_kind != "deleted" and t.path in head_graph.snapshot.path_to_sha
        ]
        ck_prio = {"renamed": 0, "modified": 1, "added": 2, "": 3}
        queryable.sort(key=lambda t: (0 if t.sig_change else 1, ck_prio.get(t.change_kind, 4), t.path, t.line))
        # Also query `__init__` of any class whose class_attr was deleted (to catch subclasses overriding `__init__` without super!),
        # and collect surviving Schema owner classes for deleted class_attrs so metadata reflection consumers stay covered.
        extra_init_specs: list[str] = []
        extra_schema_specs: list[str] = []
        for ds in deleted_symbols:
            if ds.granularity == "class_attr" and ds.owner_cls:
                hp = old_to_new_path.get(ds.old_path, ds.old_path)
                cid = f"{hp}::{ds.owner_cls}"
                if cid in head_graph.classes and head_graph.class_defines_method(cid, "__init__"):
                    spec = f"{hp}::{ds.owner_cls}.__init__"
                    if all(t.symbol != spec for t in queryable):
                        extra_init_specs.append(spec)
                if cid in head_graph.classes and head_graph.classify_schema_class(cid)[0]:
                    if all(t.symbol != cid for t in queryable) and cid not in extra_schema_specs:
                        extra_schema_specs.append(cid)

        # Query ALL queryable targets by default (never silently drop targets past 25!).
        # Only cap if `max_targets` is explicitly requested, and record dropped targets visibly.
        dropped_targets: list[TargetInfo] = []
        if max_targets is not None and max_targets > 0 and len(queryable) > max_targets:
            selected_queryable = queryable[:max_targets]
            dropped_targets = queryable[max_targets:]
            unresolved.append(
                UnresolvedItem(
                    kind="target_cap",
                    path=dropped_targets[0].path,
                    line=dropped_targets[0].line,
                    reason=(
                        f"{len(dropped_targets)} changed target(s) skipped due to explicit max_targets={max_targets} "
                        f"(first: {dropped_targets[0].symbol})"
                    ),
                    count=len(dropped_targets),
                )
            )
        else:
            selected_queryable = queryable

        specs_to_query = [t.symbol for t in selected_queryable] + extra_init_specs
        queried_specs: list[str] = []
        indirect_by_hub: dict[str, set[str]] = defaultdict(set)
        for spec in specs_to_query:
            try:
                sub_rep = head_graph.analyze_symbol(
                    spec, context=ctx, max_hops=max_hops, exhaustive=exhaustive
                )
            except (KeyError, ValueError):
                continue
            queried_specs.append(spec)
            for it in sub_rep.facts_current_context:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_fc:
                    seen_fc.add(k)
                    facts_current.append(it)
            for it in sub_rep.facts_external:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_fe:
                    seen_fe.add(k)
                    facts_external.append(it)
            for it in sub_rep.excluded_overrides:
                tsym = it.target_symbol or spec
                k = (it.path, it.line, it.symbol, it.relation, tsym)
                if k not in seen_ex:
                    seen_ex.add(k)
                    excluded.append(it)
            unresolved.extend(sub_rep.unresolved)
            for th in sub_rep.tests_direct:
                if th.path in added_test_files or (th.path, th.symbol) in added_test_syms:
                    continue
                tk = (th.path, th.line, th.symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(th)
            for grp in sub_rep.tests_indirect_grouped:
                hub_lbl = grp["hub"]
                for sp in grp.get("samples", ()):
                    if sp not in added_test_files:
                        indirect_by_hub[hub_lbl].add(sp)
                # Preserve accurate total count from single-hub queries via metadata key
                if grp.get("count", 0) > len(indirect_by_hub[hub_lbl]):
                    indirect_by_hub[hub_lbl].add(f"__count__:{grp['count']}")

        for sspec in extra_schema_specs:
            try:
                sub_rep = head_graph.analyze_symbol(
                    sspec, context=ctx, max_hops=1, exhaustive=exhaustive
                )
            except (KeyError, ValueError):
                continue
            for it in sub_rep.facts_current_context:
                if it.relation != "schema_reflection":
                    continue
                k = (it.path, it.line, it.symbol, it.relation, it.target_symbol or sspec)
                if k not in seen_fc:
                    seen_fc.add(k)
                    facts_current.append(it)
            for it in sub_rep.facts_external:
                if it.relation != "schema_reflection":
                    continue
                k = (it.path, it.line, it.symbol, it.relation, it.target_symbol or sspec)
                if k not in seen_fe:
                    seen_fe.add(k)
                    facts_external.append(it)
            for th in sub_rep.tests_direct:
                if th.relation != "schema_reflection":
                    continue
                if th.path in added_test_files or (th.path, th.symbol) in added_test_syms:
                    continue
                tk = (th.path, th.line, th.symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(th)

        # Also pull pre-existing tests that referenced deleted/moved symbols from base_graph (excluding added tests)
        for m in migrations:
            subsys = _is_test_file(m.caller_path, adapter)
            if subsys and m.caller_path not in added_test_files:
                tk = (m.caller_path, m.caller_line, m.caller_symbol)
                if tk not in seen_dt:
                    seen_dt.add(tk)
                    direct_tests.append(
                        TestHit(
                            path=m.caller_path,
                            line=m.caller_line,
                            symbol=m.caller_symbol,
                            relation="import_ref",
                            hops=1,
                            subsystem=subsys,
                            detail=f"migration status: {m.state}",
                        )
                    )

        # Deduplicate unresolved
        dedup_u: list[UnresolvedItem] = []
        seen_u: set[tuple[str, str, int, str]] = set()
        for u in unresolved:
            uk = (u.kind, u.path, u.line, u.reason)
            if uk not in seen_u:
                seen_u.add(uk)
                dedup_u.append(u)

        rank_map = {
            "direct_call": 0,
            "file_direct_via_helper": 1,
            "schema_reflection": 2,
            "subclass_ref": 3,
            "import_ref": 4,
            "mock_spec_ref": 5,
        }
        direct_tests.sort(
            key=lambda t: (
                rank_map.get(t.relation, 9),
                0 if t.subsystem == "test" else 1,
                t.hops,
                t.path,
                t.line,
            )
        )

        direct_paths_final = {t.path for t in direct_tests} | added_test_files
        tests_indirect_grouped: list[dict[str, Any]] = []
        for hub_lbl, raw_set in sorted(indirect_by_hub.items()):
            reported_cnt = 0
            samples: list[str] = []
            for entry in sorted(raw_set):
                if entry.startswith("__count__:"):
                    reported_cnt = max(reported_cnt, int(entry.split(":", 1)[1]))
                elif entry not in direct_paths_final:
                    samples.append(entry)
            if samples:
                cnt = max(reported_cnt, len(samples))
                sub_counts: dict[str, int] = defaultdict(int)
                for sp in samples:
                    sub_counts[_is_test_file(sp, adapter) or "test"] += 1
                tests_indirect_grouped.append(
                    {
                        "hub": hub_lbl,
                        "count": cnt,
                        "subsystems": dict(sorted(sub_counts.items())),
                        "samples": samples[:5],
                    }
                )
        tests_indirect_grouped.sort(key=lambda g: (-g["count"], g["hub"]))

        total_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return ImpactReport(
            repo={
                "path": str(repo_path),
                "rev": effective_head or f"{head_snap.resolved_sha}+WORKTREE",
                "base_rev": effective_base,
                "dirty": head_snap.dirty,
                "adapter": adapter.name if adapter else "generic",
                "runtime_gate_regex": (adapter if adapter is not None else GenericAdapter()).runtime_gate_pattern().pattern,
            },
            query={
                "mode": "diff",
                "base": base,
                "head": head or "WORKTREE",
                "diff_mode": diff_mode,
                "context": ctx,
                "max_hops": max_hops,
                "exhaustive": exhaustive,
                "changed_py_files": len(changes),
                **({"path_prefixes": list(path_prefixes)} if path_prefixes else {}),
            },
            targets=targets,
            facts_current_context=facts_current,
            facts_external=facts_external,
            excluded_overrides=excluded,
            guard_chains=guard_chains,
            migrations=migrations,
            unresolved=dedup_u,
            tests_direct=direct_tests,
            tests_added_in_diff=added_tests,
            tests_indirect_grouped=tests_indirect_grouped,
            stats={
                "total_py_files": head_snap.stats.total_py_files,
                "targets_total": len(targets),
                "targets_queryable": len(queryable),
                "targets_queried": len(queried_specs),
                "targets_dropped_by_cap": len(dropped_targets),
                "queried_symbols": queried_specs,
                "facts_external_total": len(facts_external),
                "tests_direct_files_total": len({t.path for t in direct_tests}),
                "base_cache_hits": base_snap.stats.cache_hits,
                "base_cache_misses": base_snap.stats.cache_misses,
                "head_cache_hits": head_snap.stats.cache_hits,
                "head_cache_misses": head_snap.stats.cache_misses,
                "snapshots_load_ms": snap_ms,
                "head_phase1_ms": head_graph.phase1_ms,
                "base_phase1_ms": base_graph.phase1_ms if base_graph is not None else 0.0,
                "total_ms": total_ms,
            },
        )
    finally:
        if owns_cache:
            cache.close()
