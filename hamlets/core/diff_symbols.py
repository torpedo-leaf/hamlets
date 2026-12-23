"""Hunk-to-symbol mapping and signature diff extraction for Git diffs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import NamedTuple

from hamlets.adapters.base import GenericAdapter, RepoConventions
from hamlets.core.facts import DeclSkeleton, ParamSpec
from hamlets.core.git_diff import FileChange, _ranges_overlap
from hamlets.core.graph import SnapshotGraph
from hamlets.core.graph_primitives import class_attrs_by_name, classify_schema_attr
from hamlets.core.snapshot import SourceSnapshot
from hamlets.schema import AddedParamSpec, SigDiff, TargetInfo, TestHit


class ChangedScope(NamedTuple):
    path: str
    owner_class: str | None
    owner_func: str | None
    hunk_ranges: list[tuple[int, int]] | None = None


class ChangedSymbolsResult(NamedTuple):
    targets: list[TargetInfo]
    deleted: list[DeletedSymbolInfo]
    added_by_name: dict[str, list[TargetInfo]]
    added_tests: list[TestHit]
    changed_head_scopes: list[ChangedScope]
    old_to_new_path: dict[str, str]


@dataclass(frozen=True)
class DeletedSymbolInfo:
    old_path: str
    old_symbol: str
    short_name: str
    owner_cls: str | None
    granularity: str
    old_line: int
    explicit_new_symbol: str = ""
    explicit_new_path: str = ""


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
            if bp.has_default != p.has_default or (
                bp.has_default and p.has_default and bp.default_repr != p.default_repr
            ):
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
) -> ChangedSymbolsResult:
    """Map FileChanges to AST-level TargetInfo, DeletedSymbolInfo, Added symbols, and Added tests."""
    targets: list[TargetInfo] = []
    seen_targets: dict[tuple[str, str], int] = {}
    deleted: list[DeletedSymbolInfo] = []
    added_by_name: dict[str, list[TargetInfo]] = defaultdict(list)
    added_tests: list[TestHit] = []
    changed_head_scopes: list[ChangedScope] = []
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
            merged_hunks = tuple(
                sorted(set(cur.modified_hunks) | set(ti.modified_hunks))
            )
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
            changed_head_scopes.append(ChangedScope(p, cls, fn, hunk_ranges))
        elif hunk_ranges is None:
            # Added scope supersedes hunk-filtered modified scope
            changed_head_scopes[scope_idx[k]] = ChangedScope(p, cls, fn, None)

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
            if (
                fc.status == "A"
                and fc.new_path
                and fc.new_path in head_graph.snapshot.path_to_sha
            ):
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
                if (
                    fc.old_path in base_snap.path_to_sha
                    and fc.new_path in head_graph.snapshot.path_to_sha
                ):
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
                    test_bcls_methods = {
                        c.name: {m.symbol_key for m in c.methods} for c in bdecl.classes
                    }
                    for hc in hdecl.classes:
                        bms = test_bcls_methods.get(hc.name, set())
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
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path, sym, fn.name, None, "function", fn.start_lineno
                    )
                )
                add_target(
                    TargetInfo(
                        sym,
                        fc.old_path,
                        fn.start_lineno,
                        fn.end_lineno,
                        "function",
                        change_kind="deleted",
                    )
                )
            for cls in bdecl.classes:
                csym = f"{fc.old_path}::{cls.name}"
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path, csym, cls.name, None, "class", cls.start_lineno
                    )
                )
                add_target(
                    TargetInfo(
                        csym,
                        fc.old_path,
                        cls.start_lineno,
                        cls.end_lineno,
                        "class",
                        change_kind="deleted",
                    )
                )
                for m in cls.methods:
                    msym = f"{fc.old_path}::{cls.name}.{m.symbol_key}"
                    deleted.append(
                        DeletedSymbolInfo(
                            fc.old_path,
                            msym,
                            m.name,
                            cls.name,
                            "method",
                            m.start_lineno,
                        )
                    )
            continue

        # 2. Pure addition (`A`)
        if (
            fc.status == "A"
            and fc.new_path
            and fc.new_path in head_graph.snapshot.path_to_sha
        ):
            hdecl = head_graph.snapshot.get_decl(fc.new_path)
            for fn in hdecl.functions:
                sym = f"{fc.new_path}::{fn.name}"
                ti = TargetInfo(
                    sym,
                    fc.new_path,
                    fn.start_lineno,
                    fn.end_lineno,
                    "function",
                    change_kind="added",
                )
                add_target(ti)
                record_added(ti, fn.name, fn.name)
                add_scope(fc.new_path, None, fn.name)
            for cls in hdecl.classes:
                csym = f"{fc.new_path}::{cls.name}"
                mro = (
                    head_graph.get_mro_names(csym) if csym in head_graph.classes else ()
                )
                ti = TargetInfo(
                    csym,
                    fc.new_path,
                    cls.start_lineno,
                    cls.end_lineno,
                    "class",
                    mro=mro,
                    change_kind="added",
                )
                add_target(ti)
                record_added(ti, cls.name, cls.name)
                for m in cls.methods:
                    msym = f"{fc.new_path}::{cls.name}.{m.symbol_key}"
                    mti = TargetInfo(
                        msym,
                        fc.new_path,
                        m.start_lineno,
                        m.end_lineno,
                        "method",
                        mro=mro,
                        change_kind="added",
                    )
                    record_added(mti, m.name, f"{cls.name}.{m.symbol_key}")
                    add_scope(fc.new_path, cls.name, m.symbol_key)
            continue

        # 3. Renamed (`R...`, including zero-hunk `R100`) or Modified (`M`)
        if not fc.old_path or not fc.new_path:
            continue
        if (
            fc.old_path not in base_snap.path_to_sha
            or fc.new_path not in head_graph.snapshot.path_to_sha
        ):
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
                        fc.old_path,
                        osym,
                        fname,
                        None,
                        "function",
                        bfn.start_lineno,
                        explicit_new_symbol=nsym,
                        explicit_new_path=fc.new_path if nsym else "",
                    )
                )
                if fname in hfn_map:
                    hfn = hfn_map[fname]
                    ti = TargetInfo(
                        nsym,
                        fc.new_path,
                        hfn.start_lineno,
                        hfn.end_lineno,
                        "function",
                        change_kind="renamed",
                    )
                    add_target(ti)
                    record_added(ti, fname, fname)
                    add_scope(fc.new_path, None, fname)
            for cname, bcls in bcls_map.items():
                osym = f"{fc.old_path}::{cname}"
                nsym = f"{fc.new_path}::{cname}" if cname in hcls_map else ""
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path,
                        osym,
                        cname,
                        None,
                        "class",
                        bcls.start_lineno,
                        explicit_new_symbol=nsym,
                        explicit_new_path=fc.new_path if nsym else "",
                    )
                )
                if cname in hcls_map:
                    hcls = hcls_map[cname]
                    mro = (
                        head_graph.get_mro_names(nsym)
                        if nsym in head_graph.classes
                        else ()
                    )
                    ti = TargetInfo(
                        nsym,
                        fc.new_path,
                        hcls.start_lineno,
                        hcls.end_lineno,
                        "class",
                        mro=mro,
                        change_kind="renamed",
                    )
                    add_target(ti)
                    record_added(ti, cname, cname)
                    hm_map = {m.symbol_key: m for m in hcls.methods}
                    for bm in bcls.methods:
                        if bm.symbol_key not in hm_map:
                            deleted.append(
                                DeletedSymbolInfo(
                                    fc.old_path,
                                    f"{fc.old_path}::{cname}.{bm.symbol_key}",
                                    bm.name,
                                    cname,
                                    "method",
                                    bm.start_lineno,
                                )
                            )
                            add_target(
                                TargetInfo(
                                    f"{fc.old_path}::{cname}.{bm.symbol_key}",
                                    fc.old_path,
                                    bm.start_lineno,
                                    bm.end_lineno,
                                    "method",
                                    change_kind="deleted",
                                )
                            )

        # Declaration-level additions & deletions (works for both M and R<100)
        for fname, bfn in bfn_map.items():
            if fname not in hfn_map and not is_rename:
                osym = f"{fc.old_path}::{fname}"
                deleted.append(
                    DeletedSymbolInfo(
                        fc.old_path, osym, fname, None, "function", bfn.start_lineno
                    )
                )
                add_target(
                    TargetInfo(
                        osym,
                        fc.old_path,
                        bfn.start_lineno,
                        bfn.end_lineno,
                        "function",
                        change_kind="deleted",
                    )
                )
        for fname, hfn in hfn_map.items():
            if fname not in bfn_map:
                nsym = f"{fc.new_path}::{fname}"
                ti = TargetInfo(
                    nsym,
                    fc.new_path,
                    hfn.start_lineno,
                    hfn.end_lineno,
                    "function",
                    change_kind="added",
                )
                add_target(ti)
                record_added(ti, fname, fname)
                add_scope(fc.new_path, None, fname)

        for cname, bcls in bcls_map.items():
            if cname not in hcls_map:
                if not is_rename:
                    osym = f"{fc.old_path}::{cname}"
                    deleted.append(
                        DeletedSymbolInfo(
                            fc.old_path, osym, cname, None, "class", bcls.start_lineno
                        )
                    )
                    add_target(
                        TargetInfo(
                            osym,
                            fc.old_path,
                            bcls.start_lineno,
                            bcls.end_lineno,
                            "class",
                            change_kind="deleted",
                        )
                    )
                continue
            hcls = hcls_map[cname]
            bm_map = {m.symbol_key: m for m in bcls.methods}
            hm_map = {m.symbol_key: m for m in hcls.methods}
            ba_map = class_attrs_by_name(bcls)
            ha_map = class_attrs_by_name(hcls)
            csym_h = f"{fc.new_path}::{cname}"
            mro = (
                head_graph.get_mro_names(csym_h) if csym_h in head_graph.classes else ()
            )

            for mkey, bm in bm_map.items():
                if mkey not in hm_map:
                    osym = f"{fc.old_path}::{cname}.{mkey}"
                    deleted.append(
                        DeletedSymbolInfo(
                            fc.old_path, osym, bm.name, cname, "method", bm.start_lineno
                        )
                    )
                    add_target(
                        TargetInfo(
                            osym,
                            fc.old_path,
                            bm.start_lineno,
                            bm.end_lineno,
                            "method",
                            change_kind="deleted",
                        )
                    )
            for mkey, hm in hm_map.items():
                if mkey not in bm_map:
                    nsym = f"{fc.new_path}::{cname}.{mkey}"
                    ti = TargetInfo(
                        nsym,
                        fc.new_path,
                        hm.start_lineno,
                        hm.end_lineno,
                        "method",
                        mro=mro,
                        change_kind="added",
                    )
                    add_target(ti)
                    record_added(ti, hm.name, f"{cname}.{mkey}")
                    add_scope(fc.new_path, cname, mkey)
            for aname, ba in ba_map.items():
                if aname not in ha_map:
                    osym = f"{fc.old_path}::{cname}.{aname}"
                    deleted.append(
                        DeletedSymbolInfo(
                            fc.old_path, osym, aname, cname, "class_attr", ba.lineno
                        )
                    )
                    add_target(
                        TargetInfo(
                            osym,
                            fc.old_path,
                            ba.lineno,
                            ba.end_lineno,
                            "class_attr",
                            change_kind="deleted",
                        )
                    )
            for aname, ha in ha_map.items():
                if aname not in ba_map:
                    nsym = f"{fc.new_path}::{cname}.{aname}"
                    ti = TargetInfo(
                        nsym,
                        fc.new_path,
                        ha.lineno,
                        ha.end_lineno,
                        "class_attr",
                        mro=mro,
                        change_kind="added",
                    )
                    add_target(ti)
                    record_added(ti, aname, f"{cname}.{aname}")
            is_sc, sc_kind = head_graph.classify_schema_class(csym_h)
            if is_sc:
                base_kinds = {
                    name: classify_schema_attr(attr, bdecl)
                    for name, attr in ba_map.items()
                }
                head_kinds = {
                    name: classify_schema_attr(attr, hdecl)
                    for name, attr in ha_map.items()
                }
                base_fields = [n for n, k in base_kinds.items() if k == "field"]
                head_fields = [n for n, k in head_kinds.items() if k == "field"]
                common_b = [n for n in base_fields if head_kinds.get(n) == "field"]
                common_h = [n for n in head_fields if base_kinds.get(n) == "field"]
                schema_notes: list[str] = []
                for name, before in base_kinds.items():
                    after = head_kinds.get(name)
                    if after and (before == "field") != (after == "field"):
                        schema_notes.append(
                            f"{sc_kind} field change: {name} ({before} -> {after})"
                        )
                    elif after and before != after and "unannotated" in (before, after):
                        action = "removed" if after == "unannotated" else "added"
                        ha_attr = ha_map[name]
                        add_target(
                            TargetInfo(
                                f"{fc.new_path}::{cname}.{name}",
                                fc.new_path,
                                ha_attr.lineno,
                                ha_attr.end_lineno,
                                "class_attr",
                                mro=mro,
                                change_kind="modified",
                                sig_change=f"{sc_kind} {name}: annotation {action} ({before} -> {after})",
                            )
                        )
                if common_b != common_h:
                    schema_notes.append(f"reordered {sc_kind} fields")
                # Positional structs (`array_like=True` / `NamedTuple`) shift all following slot indices
                # whenever a new field is inserted before any surviving existing field.
                if common_h and (
                    "array_like=True" in sc_kind or sc_kind == "NamedTuple"
                ):
                    last_existing_idx = head_fields.index(common_h[-1])
                    non_tail = [
                        n
                        for n in head_fields[:last_existing_idx]
                        if base_kinds.get(n) != "field"
                    ]
                    if non_tail:
                        shown = ", ".join(non_tail[:3]) + (
                            f" +{len(non_tail) - 3}" if len(non_tail) > 3 else ""
                        )
                        schema_notes.append(
                            f"non-tail field insertion in {sc_kind} ({shown})"
                        )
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
                mro = (
                    head_graph.get_mro_names(csym) if csym in head_graph.classes else ()
                )
                ti = TargetInfo(
                    csym,
                    fc.new_path,
                    hcls.start_lineno,
                    hcls.end_lineno,
                    "class",
                    mro=mro,
                    change_kind="added",
                )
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
                    sd = _diff_param_specs(
                        bfn_prev.params, fn.params, is_bound_method=False
                    )
                    hunks = _overlapping_hunks(
                        fn.start_lineno, fn.end_lineno, fc.new_ranges
                    )
                    add_target(
                        TargetInfo(
                            sym,
                            fc.new_path,
                            fn.start_lineno,
                            fn.end_lineno,
                            "function",
                            change_kind="modified",
                            sig_change=sc,
                            sig_diff=sd,
                            modified_hunks=hunks,
                        )
                    )
                    add_scope(fc.new_path, None, fn.name, fc.new_ranges)

        for cls in hdecl.classes:
            if cls.name not in bcls_map:
                continue
            csym = f"{fc.new_path}::{cls.name}"
            mro = head_graph.get_mro_names(csym) if csym in head_graph.classes else ()
            bm_dict = {m.symbol_key: m for m in bcls_map[cls.name].methods}
            ba_names = {a.name for a in bcls_map[cls.name].class_attrs}
            cls_member_hunks: set[int] = set()

            for m in cls.methods:
                for idx, (rs, re_) in enumerate(fc.new_ranges):
                    if m.start_lineno <= re_ and rs <= m.end_lineno:
                        matched_new_hunks.add(idx)
                        cls_member_hunks.add(idx)
                        if m.symbol_key in bm_dict:
                            sym = f"{fc.new_path}::{cls.name}.{m.symbol_key}"
                            bm_prev = bm_dict[m.symbol_key]
                            sc = _diff_param_sig(
                                bm_prev.param_defaults, m.param_defaults
                            )
                            sd = _diff_param_specs(
                                bm_prev.params,
                                m.params,
                                is_bound_method=not m.is_static,
                            )
                            hunks = _overlapping_hunks(
                                m.start_lineno, m.end_lineno, fc.new_ranges
                            )
                            add_target(
                                TargetInfo(
                                    sym,
                                    fc.new_path,
                                    m.start_lineno,
                                    m.end_lineno,
                                    "method",
                                    mro=mro,
                                    change_kind="modified",
                                    sig_change=sc,
                                    sig_diff=sd,
                                    modified_hunks=hunks,
                                )
                            )
                            add_scope(
                                fc.new_path, cls.name, m.symbol_key, fc.new_ranges
                            )
            for a in cls.class_attrs:
                for idx, (rs, re_) in enumerate(fc.new_ranges):
                    if a.lineno <= re_ and rs <= a.end_lineno:
                        matched_new_hunks.add(idx)
                        cls_member_hunks.add(idx)
                        if a.name in ba_names:
                            sym = f"{fc.new_path}::{cls.name}.{a.name}"
                            hunks = _overlapping_hunks(
                                a.lineno, a.end_lineno, fc.new_ranges
                            )
                            add_target(
                                TargetInfo(
                                    sym,
                                    fc.new_path,
                                    a.lineno,
                                    a.end_lineno,
                                    "class_attr",
                                    mro=mro,
                                    change_kind="modified",
                                    modified_hunks=hunks,
                                )
                            )

            # Class header/decorator/base change outside methods/attrs
            for idx, (rs, re_) in enumerate(fc.new_ranges):
                if (
                    idx not in cls_member_hunks
                    and cls.start_lineno <= re_
                    and rs <= cls.end_lineno
                ):
                    matched_new_hunks.add(idx)
                    hunks = _overlapping_hunks(
                        cls.start_lineno, cls.end_lineno, fc.new_ranges
                    )
                    add_target(
                        TargetInfo(
                            csym,
                            fc.new_path,
                            cls.start_lineno,
                            cls.end_lineno,
                            "class",
                            mro=mro,
                            change_kind="modified",
                            modified_hunks=hunks,
                        )
                    )

        # Also map pure-deletion hunks (old_ranges) inside surviving methods/functions
        for bfn in bdecl.functions:
            if bfn.name in hfn_map and _ranges_overlap(
                bfn.start_lineno, bfn.end_lineno, fc.old_ranges
            ):
                hfn = hfn_map[bfn.name]
                sym = f"{fc.new_path}::{hfn.name}"
                sc = _diff_param_sig(bfn.param_defaults, hfn.param_defaults)
                sd = _diff_param_specs(bfn.params, hfn.params, is_bound_method=False)
                hunks = _overlapping_hunks(
                    hfn.start_lineno, hfn.end_lineno, fc.new_ranges
                )
                add_target(
                    TargetInfo(
                        sym,
                        fc.new_path,
                        hfn.start_lineno,
                        hfn.end_lineno,
                        "function",
                        change_kind="modified",
                        sig_change=sc,
                        sig_diff=sd,
                        modified_hunks=hunks,
                    )
                )
                add_scope(
                    fc.new_path,
                    None,
                    hfn.name,
                    fc.new_ranges or [(hfn.start_lineno, hfn.end_lineno)],
                )
        for bcls in bdecl.classes:
            if bcls.name not in hcls_map:
                continue
            hcls = hcls_map[bcls.name]
            hm_map = {m.symbol_key: m for m in hcls.methods}
            csym = f"{fc.new_path}::{hcls.name}"
            mro = head_graph.get_mro_names(csym) if csym in head_graph.classes else ()
            for bm in bcls.methods:
                if bm.symbol_key in hm_map and _ranges_overlap(
                    bm.start_lineno, bm.end_lineno, fc.old_ranges
                ):
                    hm = hm_map[bm.symbol_key]
                    sym = f"{fc.new_path}::{hcls.name}.{hm.symbol_key}"
                    sc = _diff_param_sig(bm.param_defaults, hm.param_defaults)
                    sd = _diff_param_specs(
                        bm.params, hm.params, is_bound_method=not hm.is_static
                    )
                    hunks = _overlapping_hunks(
                        hm.start_lineno, hm.end_lineno, fc.new_ranges
                    )
                    add_target(
                        TargetInfo(
                            sym,
                            fc.new_path,
                            hm.start_lineno,
                            hm.end_lineno,
                            "method",
                            mro=mro,
                            change_kind="modified",
                            sig_change=sc,
                            sig_diff=sd,
                            modified_hunks=hunks,
                        )
                    )
                    add_scope(
                        fc.new_path,
                        hcls.name,
                        hm.symbol_key,
                        fc.new_ranges or [(hm.start_lineno, hm.end_lineno)],
                    )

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

    return ChangedSymbolsResult(
        targets=targets,
        deleted=deleted,
        added_by_name=added_by_name,
        added_tests=added_tests,
        changed_head_scopes=changed_head_scopes,
        old_to_new_path=old_to_new_path,
    )
