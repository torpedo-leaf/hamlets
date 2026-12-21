"""Indirect test hub collection for Impact analysis."""

from __future__ import annotations

from collections import defaultdict
from pathlib import PurePosixPath
from typing import Any

from hamlets.core.impact_state import ImpactRun
from hamlets.schema import EvidenceItem


def _collect_indirect_test_hubs(
    run: ImpactRun,
    facts_current: list[EvidenceItem],
    facts_external: list[EvidenceItem],
) -> list[dict[str, Any]]:
    """Group indirect existing tests by public hub class (strictly below direct_tests)."""
    graph = run.graph
    indirect_test_hubs: list[dict[str, Any]] = []
    direct_test_paths = {t.path for t in run.direct_tests}
    hub_specs: list[tuple[str, str, str]] = []  # (hub_path, hub_short_name, hub_label)
    seen_hubs: set[tuple[str, str]] = set()

    def add_hub(hpath: str, hname: str) -> None:
        if not hname or hname.startswith("_") or graph._is_test_path(hpath) is not None:
            return
        hk = (hpath, hname)
        if hk not in seen_hubs:
            seen_hubs.add(hk)
            hub_specs.append((hpath, hname, f"{PurePosixPath(hpath).stem}.{hname}"))

    # 1. Public classes reached via 2-hop callers
    for hcid in sorted(run.second_hop_hub_classes):
        hp, hc = hcid.split("::", 1)
        add_hub(hp, hc)
    # 2. Public parameter-annotated hub classes of a function target
    if run.target_func_id and run.target_func_id in graph.functions:
        fnode = graph.functions[run.target_func_id]
        for _, pexpr in fnode.decl.params_annotations:
            for rcid in graph.resolve_name_in_module(fnode.path, pexpr):
                if rcid in graph.classes:
                    hp, hc = rcid.split("::", 1)
                    add_hub(hp, hc)
    # 3. Direct 1-hop/2-hop public production callers
    for ev in facts_current + facts_external:
        if ev.relation in ("calls", "callback_ref", "constructs"):
            root_sym = ev.symbol.split(".", 1)[0]
            add_hub(ev.path, root_sym)
    # 4. Target's own public class if querying a private/internal method
    if run.target_cls_id and run.target_cls_id in graph.classes:
        tp, tc = run.target_cls_id.split("::", 1)
        add_hub(tp, tc)

    indirect_seen_paths = set(direct_test_paths)
    for hpath, hname, hlabel in hub_specs[:6]:
        hmod = graph.path_to_mod.get(hpath, "")
        if not hmod:
            continue
        cand_test_files = graph.reverse_module_importers.get(
            hmod, set()
        ) | graph.reverse_module_importers.get(f"{hmod}.{hname}", set())
        matched_paths: list[str] = []
        sub_counts: dict[str, int] = defaultdict(int)
        for tp in sorted(cand_test_files):
            if tp in indirect_seen_paths:
                continue
            subsys = graph._is_test_path(tp)
            if subsys is None:
                continue
            if hname not in graph.snapshot.get_tokens(tp):
                continue
            matched_paths.append(tp)
            sub_counts[subsys] += 1
        if matched_paths:
            matched_paths.sort(
                key=lambda p: (0 if graph._is_test_path(p) == "test" else 1, p)
            )
            indirect_test_hubs.append(
                {
                    "hub": hlabel,
                    "count": len(matched_paths),
                    "subsystems": dict(sorted(sub_counts.items())),
                    "samples": matched_paths[:5],
                }
            )
            indirect_seen_paths.update(matched_paths)

    return indirect_test_hubs
