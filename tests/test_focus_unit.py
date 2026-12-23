"""Offline deterministic unit tests for Hamlets v0.0.8 Focus Mode."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from hamlets.api import analyze_focus
from hamlets.cli import main as cli_main
from hamlets.core.eval import TriState, TriStateEvaluator, parse_typed_value
from hamlets.core.graph import SnapshotGraph
from hamlets.core.snapshot import BlobAstCache, SourceSnapshot


def _write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")


MINI_REPO = {
    "python/sglang/srt/models/__init__.py": "",
    "python/sglang/srt/models/base_m.py": """\
class BaseMLP:
    pass

class BaseModel:
    def __init__(self, config, decoder_layer_type=None):
        self.config = config
    def forward(self, x):
        return x
""",
    "python/sglang/srt/models/child_m.py": """\
from sglang.srt.models.base_m import BaseMLP as ChildMLP
from sglang.srt.models.base_m import BaseModel

class ChildLayer:
    def __init__(self, config):
        self.mlp = ChildMLP()

class ChildModel(BaseModel):
    def __init__(self, config):
        super().__init__(config=config, decoder_layer_type=ChildLayer)
    def forward(self, x):
        return x + 1

class ChildForCausalLM:
    def __init__(self, config):
        self.model = ChildModel(config)

EntryClass = ChildForCausalLM
""",
    "python/sglang/srt/models/child_embed.py": """\
from sglang.srt.models.child_m import ChildModel as ChildBackbone

class ChildModel:
    def __init__(self, config):
        self.model = ChildBackbone(config)

EntryClass = ChildModel
""",
    "python/sglang/srt/models/dyn_model.py": """\
def _make_entry():
    raise RuntimeError("MUST NEVER BE EXECUTED")

EntryClass = _make_entry()
""",
    "python/sglang/srt/disaggregation/mode.py": """\
class DisaggregationMode:
    NULL = "null"
    PREFILL = "prefill"
    DECODE = "decode"
""",
    "python/sglang/srt/disaggregation/role_switch.py": """\
def run_event_loop_supervisor(scheduler, dispatch_once):
    return dispatch_once(scheduler)

def handle_pd_role_switch(scheduler, recv_req):
    pass
""",
    "python/sglang/srt/disaggregation/decode.py": """\
class DecodeMixin:
    def event_loop_normal_disagg_decode(self):
        pass
    def event_loop_overlap_disagg_decode(self):
        pass
""",
    "python/sglang/srt/disaggregation/prefill.py": """\
class PrefillMixin:
    def event_loop_normal_disagg_prefill(self):
        pass
    def event_loop_overlap_disagg_prefill(self):
        pass
""",
    "python/sglang/srt/managers/scheduler_pp_mixin.py": """\
class PPMixin:
    def event_loop_pp(self):
        pass
    def event_loop_pp_disagg_decode(self):
        pass
    def event_loop_pp_disagg_prefill(self):
        pass
""",
    "python/sglang/srt/managers/scheduler.py": """\
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.decode import DecodeMixin
from sglang.srt.disaggregation.prefill import PrefillMixin
from sglang.srt.managers.scheduler_pp_mixin import PPMixin

class Scheduler(DecodeMixin, PrefillMixin, PPMixin):
    def event_loop_normal(self):
        pass
    def event_loop_overlap(self):
        pass

def dispatch_event_loop(scheduler):
    if scheduler.server_args.enable_pd_role_switch:
        return role_switch.run_event_loop_supervisor(scheduler, _dispatch_event_loop_once)
    return _dispatch_event_loop_once(scheduler)

def _dispatch_event_loop_once(scheduler):
    overlap = get_schedule().launches_before_result
    disaggregation_mode = scheduler.disaggregation_mode
    if disaggregation_mode == DisaggregationMode.NULL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp()
        elif overlap:
            scheduler.event_loop_overlap()
        else:
            scheduler.event_loop_normal()
    elif disaggregation_mode == DisaggregationMode.PREFILL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_prefill()
        elif overlap:
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            scheduler.event_loop_normal_disagg_prefill()
    elif disaggregation_mode == DisaggregationMode.DECODE:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_decode()
        elif overlap:
            scheduler.event_loop_overlap_disagg_decode()
        else:
            scheduler.event_loop_normal_disagg_decode()
""",
    "python/sglang/srt/layers/attention/alpha_backend.py": """\
class AlphaAttnBackend:
    pass
""",
    "python/sglang/srt/layers/attention/beta_backend.py": """\
class BetaAttnBackend:
    pass
""",
    "python/sglang/srt/layers/attention/beta_mla_backend.py": """\
class BetaMLAAttnBackend:
    pass
""",
    "python/sglang/srt/layers/attention/attention_registry.py": """\
def register_attention_backend(name):
    def dec(fn):
        return fn
    return dec

@register_attention_backend("alpha")
def create_alpha_backend(runner):
    assert not runner.model_config.is_encoder_decoder
    from sglang.srt.layers.attention.alpha_backend import AlphaAttnBackend
    return AlphaAttnBackend(runner)

@register_attention_backend("beta")
def create_beta_backend(runner):
    if not runner.use_mla_backend:
        from sglang.srt.layers.attention.beta_backend import BetaAttnBackend
        return wrap_cls(BetaAttnBackend)(runner)
    else:
        from sglang.srt.layers.attention.beta_mla_backend import BetaMLAAttnBackend
        return BetaMLAAttnBackend(runner)
""",
}


class TestFocusUnit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "repo"
        self.cache = Path(self.tmp.name) / "cache.sqlite"
        _write_files(self.root, MINI_REPO)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_scope_and_unused_bindings(self) -> None:
        rep = analyze_focus(
            self.root,
            arch="ChildForCausalLM",
            attn_backend="beta",
            confirmed={
                "UNRELATED": 0,
                "runner.use_mla_backend": False,
                "unused()": None,
            },
            cache_path=self.cache,
        )
        self.assertEqual(set(rep.groups), {"model", "attention_backend"})
        usage = json.loads(rep.to_json())["deployment"]["input_usage"]["confirmed"]
        self.assertEqual(usage["arch"]["selector"], "model")
        self.assertEqual(usage["attn_backend"]["selector"], "attention_backend")
        self.assertEqual(
            usage["runner.use_mla_backend"]["reads"],
            {"attention_backend": ["runner.use_mla_backend"]},
        )
        self.assertEqual(usage["UNRELATED"]["reads"], {})
        self.assertEqual(usage["unused()"]["reads"], {})
        for text in (rep.to_summary(), rep.to_agent_brief()):
            self.assertNotIn("Scheduler Event Loop", text)
            self.assertNotIn("role_switch", text)
            self.assertIn("Not read", text)
            self.assertIn("UNRELATED", text)
        self.assertLessEqual(len(rep.to_agent_brief(321).encode()), 321)

    def test_scheduler_scope_preserves_raw_inputs_and_ranking(self) -> None:
        for options in (
            {"role_switch": False},
            {"overlap": False},
            {"pp_size": 1},
            {"desired": {"overlap": False}},
            {"confirmed": {"scheduler.enable_overlap_mlx": False}},
        ):
            with self.subTest(options=options):
                rep = analyze_focus(self.root, **options, cache_path=self.cache)
                self.assertEqual(set(rep.groups), {"scheduler"})
        rep = analyze_focus(
            self.root,
            arch="ChildForCausalLM",
            pp_size=1,
            confirmed={
                "scheduler.disaggregation_mode": "decode",
                "scheduler.server_args.enable_pd_role_switch": False,
            },
            desired={"overlap": False, "irrelevant": 0},
            cache_path=self.cache,
        )
        self.assertEqual(set(rep.groups), {"model", "scheduler"})
        usage = rep.deployment["input_usage"]
        self.assertIn(
            "get_parallel().pp_size",
            usage["confirmed"]["pp_size"]["reads"]["scheduler"],
        )
        self.assertEqual(
            usage["desired"]["overlap"]["reads"]["scheduler"],
            ["get_schedule().launches_before_result"],
        )
        self.assertEqual(usage["desired"]["irrelevant"]["reads"], {})
        self.assertEqual(len(rep.groups["scheduler"].candidates), 2)

    def test_raw_none_overrides_scheduler_aliases(self) -> None:
        raw = {
            "scheduler.disaggregation_mode": None,
            "scheduler.server_args.enable_pd_role_switch": None,
        }
        only = analyze_focus(self.root, confirmed=raw, cache_path=self.cache)
        mixed = analyze_focus(
            self.root,
            role="decode",
            role_switch=True,
            confirmed=raw,
            cache_path=self.cache,
        )
        self.assertIn("scheduler", only.groups)
        self.assertEqual(only.groups, mixed.groups)
        usage = mixed.deployment["input_usage"]["confirmed"]
        for key in raw:
            self.assertEqual(usage[key]["reads"], {"scheduler": [key]})
        for key in ("role", "role_switch"):
            self.assertEqual(usage[key]["reads"], {})

    def test_explicit_inputs_shadow_hints_without_claiming_the_hint_was_read(
        self,
    ) -> None:
        rep = analyze_focus(
            self.root,
            attn_backend="beta",
            confirmed={"runner.use_mla_backend": True},
            desired={"runner.use_mla_backend": False},
            cache_path=self.cache,
        )
        self.assertEqual(list(rep.groups), ["attention_backend"])
        usage = rep.deployment["input_usage"]
        self.assertEqual(usage["desired"]["runner.use_mla_backend"]["reads"], {})
        self.assertEqual(
            usage["confirmed"]["runner.use_mla_backend"]["reads"],
            {"attention_backend": ["runner.use_mla_backend"]},
        )
        self.assertIn(
            "BetaMLAAttnBackend",
            [e.symbol for e in rep.groups["attention_backend"].selected],
        )

    def test_config_and_binding_only_queries(self) -> None:
        cfg = Path(self.tmp.name) / "config.json"
        cfg.write_text(
            json.dumps({"architectures": ["ChildForCausalLM", "ChildModel"]}),
            encoding="utf-8",
        )
        rep = analyze_focus(self.root, model_config=cfg, cache_path=self.cache)
        self.assertEqual(list(rep.groups), ["model"])
        self.assertNotIn("Scheduler", rep.to_agent_brief())
        unknown = analyze_focus(self.root, confirmed={"typo": 1}, cache_path=self.cache)
        self.assertFalse(unknown.groups)
        for text in (unknown.to_summary(), unknown.to_agent_brief()):
            self.assertIn("--arch", text)
            self.assertIn("Not read", text)

    def test_missing_spec_source_does_not_hide_the_request(self) -> None:
        rep = analyze_focus(
            self.root, spec="EAGLE3", arch="ChildForCausalLM", cache_path=self.cache
        )
        self.assertEqual(list(rep.groups), ["model", "speculative"])
        self.assertIn("unavailable", rep.to_agent_brief())
        self.assertFalse(rep.groups["speculative"].selected)

    def test_kleene_tristate_logic(self) -> None:
        cache = BlobAstCache(self.cache)
        try:
            snap = SourceSnapshot.from_worktree(self.root, cache)
            graph = SnapshotGraph(snap)
            ev = TriStateEvaluator(
                graph,
                "python/sglang/srt/managers/scheduler.py",
                {"a": True, "b": False, "n": 2},
            )
            import ast

            self.assertEqual(
                ev.eval_expr(
                    ast.parse("a and b", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.FALSE,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("b and unk", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.FALSE,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("a or unk", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.TRUE,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("a and unk", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.UNKNOWN,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("not unk", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.UNKNOWN,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("n > 1", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.TRUE,
            )
            self.assertEqual(
                ev.eval_expr(
                    ast.parse("n == 1", mode="eval").body, {}, ev.confirmed_env
                ).to_tristate(),
                TriState.FALSE,
            )
            self.assertEqual(parse_typed_value("true"), True)
            self.assertEqual(parse_typed_value("false"), False)
            self.assertEqual(parse_typed_value("42"), 42)
        finally:
            cache.close()

    def test_model_reuse_alias_and_override_exclusion(self) -> None:
        rep = analyze_focus(
            self.root,
            arch="ChildForCausalLM",
            role="decode",
            pp_size=1,
            overlap=False,
            role_switch=False,
            attn_backend="alpha",
            cache_path=self.cache,
        )
        m = rep.groups["model"]
        self.assertIn(
            ("python/sglang/srt/models/child_m.py", "ChildForCausalLM"),
            {(x.path, x.symbol) for x in m.selected},
        )
        self.assertIn(
            ("python/sglang/srt/models/child_m.py", "ChildModel"),
            {(x.path, x.symbol) for x in m.selected},
        )
        self.assertIn(
            ("python/sglang/srt/models/child_m.py", "ChildLayer"),
            {(x.path, x.symbol) for x in m.selected},
        )
        # Shared dependencies include BaseModel.__init__ and BaseMLP, NOT BaseModel.forward
        shared = {(x.path, x.symbol) for x in m.shared_dependencies}
        self.assertIn(
            ("python/sglang/srt/models/base_m.py", "BaseModel.__init__"), shared
        )
        self.assertIn(("python/sglang/srt/models/base_m.py", "BaseMLP"), shared)
        self.assertNotIn(
            ("python/sglang/srt/models/base_m.py", "BaseModel.forward"), shared
        )
        # BaseModel.forward explicitly flagged in excluded_overrides with static_only confidence
        self.assertIn(
            ("python/sglang/srt/models/base_m.py", "BaseModel.forward"),
            {(x.path, x.symbol) for x in m.excluded_overrides},
        )
        self.assertTrue(
            all(x.confidence == "static_only" for x in m.excluded_overrides)
        )
        self.assertIn("[Overridden (No Static Base Call)]", rep.to_summary())
        # Alias ChildMLP -> BaseMLP explained
        self.assertTrue(any("ChildMLP -> BaseMLP" in a.symbol for a in m.aliases))

    def test_registry_entry_disambiguates_same_name_backbone(self) -> None:
        rep = analyze_focus(self.root, arch="ChildModel", cache_path=self.cache)
        m = rep.groups["model"]
        # Must hit child_embed.py EntryClass first, then resolve via alias to child_m.py::ChildModel
        self.assertEqual(m.selected[0].path, "python/sglang/srt/models/child_embed.py")
        self.assertEqual(m.selected[0].symbol, "ChildModel")
        self.assertEqual(m.selected[0].relation, "registry_entry")
        self.assertIn(
            ("python/sglang/srt/models/child_m.py", "ChildModel"),
            {(x.path, x.symbol) for x in m.selected},
        )
        self.assertTrue(
            any("ChildBackbone -> ChildModel" in a.symbol for a in m.aliases)
        )

    def test_dynamic_registry_x1_never_executes_and_reports_unresolved(self) -> None:
        rep = analyze_focus(self.root, arch="MissingDynModel", cache_path=self.cache)
        self.assertEqual(rep.groups["model"].selected, [])
        self.assertTrue(
            any(
                u.kind == "dynamic_registry" and u.path.endswith("dyn_model.py")
                for u in rep.unresolved
            )
        )

    def test_desired_ranks_without_pruning_and_confirmed_folds(self) -> None:
        # Missing overlap, but desired overlap=False -> BOTH candidates preserved, normal ranked first
        rep = analyze_focus(
            self.root,
            role="decode",
            pp_size=1,
            role_switch=False,
            attn_backend="beta",
            desired={"overlap": False, "runner.use_mla_backend": True},
            cache_path=self.cache,
        )
        sc = rep.groups["scheduler"]
        self.assertEqual(sc.selected, [])
        cand_syms = [c.symbol for c in sc.candidates]
        self.assertEqual(
            cand_syms,
            [
                "DecodeMixin.event_loop_normal_disagg_decode",
                "DecodeMixin.event_loop_overlap_disagg_decode",
            ],
        )
        self.assertTrue(sc.candidates[0].desired_match)
        self.assertFalse(sc.candidates[1].desired_match)
        self.assertTrue(
            any(
                u.expr == "get_schedule().launches_before_result"
                for u in sc.unconfirmed_conditions
            )
        )

        # Attention beta: desired runner.use_mla_backend=True ranks BetaMLAAttnBackend first WITHOUT pruning BetaAttnBackend
        at = rep.groups["attention_backend"]
        self.assertEqual([x.symbol for x in at.selected], ["create_beta_backend"])
        self.assertEqual(
            [c.symbol for c in at.candidates], ["BetaMLAAttnBackend", "BetaAttnBackend"]
        )
        self.assertTrue(at.candidates[0].desired_match)
        self.assertFalse(at.candidates[1].desired_match)

        # Now confirm runner.use_mla_backend=False -> BetaMLAAttnBackend folded!
        # Because wrap_cls is opaque (cannot be proven identity), BetaAttnBackend stays candidate + unresolved (A4).
        rep_conf = analyze_focus(
            self.root,
            attn_backend="beta",
            confirmed={"runner.use_mla_backend": False},
            cache_path=self.cache,
        )
        at2 = rep_conf.groups["attention_backend"]
        self.assertEqual([x.symbol for x in at2.selected], ["create_beta_backend"])
        self.assertEqual([c.symbol for c in at2.candidates], ["BetaAttnBackend"])
        self.assertEqual(
            [f.symbol for f in at2.folded_branches], ["BetaMLAAttnBackend"]
        )
        self.assertTrue(
            any(
                u.kind == "dynamic_dispatch" and "wrap_cls" in u.reason
                for u in rep_conf.unresolved
            )
        )

    def test_model_config_json_and_cli_formats(self) -> None:
        cfg = Path(self.tmp.name) / "config.json"
        cfg.write_text(
            json.dumps({"architectures": ["ChildForCausalLM"]}), encoding="utf-8"
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "focus",
                    "--repo",
                    str(self.root),
                    "--model-config",
                    str(cfg),
                    "--role",
                    "decode",
                    "--pp-size",
                    "1",
                    "--overlap",
                    "false",
                    "--role-switch",
                    "false",
                    "--attn-backend",
                    "alpha",
                    "--cache-dir",
                    str(Path(self.tmp.name)),
                    "--format",
                    "json",
                ]
            )
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["deployment"]["confirmed"]["arch"], "ChildForCausalLM")
        self.assertEqual(
            payload["groups"]["scheduler"]["selected"][0]["symbol"],
            "DecodeMixin.event_loop_normal_disagg_decode",
        )

        # Verify summary expansion of folded branches and bounded agent format
        rep = analyze_focus(
            self.root,
            model_config=cfg,
            role="decode",
            pp_size=1,
            overlap=False,
            role_switch=False,
            attn_backend="alpha",
            cache_path=self.cache,
        )
        s_collapsed = rep.to_summary(show_folded=False)
        s_expanded = rep.to_summary(show_folded=True)
        self.assertIn("--show-folded", s_collapsed)
        self.assertIn("PrefillMixin.event_loop_normal_disagg_prefill", s_expanded)
        brief = rep.to_agent_brief(max_bytes=1024)
        self.assertLessEqual(len(brief.encode("utf-8")), 1024)

    def test_pure_inheritance_class_attr_factory_early_return_and_tuple_unpack(
        self,
    ) -> None:
        # Extend mini repo with pure-inherited model, class-attr factory, early-return + tuple unpack backend, and spec worker
        _write_files(
            self.root,
            {
                "python/sglang/srt/models/v2_base.py": """\
class V2Layer:
    pass

class V2Backbone:
    decoder_layer_cls = V2Layer
    def __init__(self, config):
        self.layers = make_layers(config.num_hidden_layers, lambda i, prefix="": self.decoder_layer_cls(config))

class V2ForCausalLM:
    model_cls = V2Backbone
    def __init__(self, config):
        self.model = self.model_cls(config)
    def forward(self, x):
        return self.model(x)

class V3ForCausalLM(V2ForCausalLM):
    pass

EntryClass = [V2ForCausalLM, V3ForCausalLM]
""",
                "python/sglang/srt/layers/attention/gamma_backend.py": "class GammaBackend:\n    pass\n",
                "python/sglang/srt/layers/attention/gamma_alt_backend.py": "class GammaAltBackend:\n    pass\n",
                "python/sglang/srt/layers/attention/extra_attn.py": """\
def register_attention_backend(name):
    def dec(fn):
        return fn
    return dec

@register_attention_backend("gamma")
def create_gamma(runner):
    major, minor = get_cap()
    assert major >= 8
    if _is_alt:
        from sglang.srt.layers.attention.gamma_alt_backend import GammaAltBackend
        return GammaAltBackend(runner)
    from sglang.srt.layers.attention.gamma_backend import GammaBackend
    return GammaBackend(runner)
""",
                "python/sglang/srt/speculative/eagle_w.py": "class EagleW:\n    pass\n",
                "python/sglang/srt/speculative/ml_eagle_w.py": "class MultiLayerEagleW:\n    pass\n",
                "python/sglang/srt/speculative/ngram_w.py": "class NgramW:\n    pass\n",
                "python/sglang/srt/speculative/spec_info.py": """\
from enum import Enum, auto

class SpeculativeAlgorithm(Enum):
    NONE = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    NGRAM = auto()

    def is_ngram(self):
        return self == SpeculativeAlgorithm.NGRAM

    def is_eagle(self):
        return self in (SpeculativeAlgorithm.EAGLE, SpeculativeAlgorithm.EAGLE3)

    def create_worker(self, server_args):
        if self.is_ngram():
            from sglang.srt.speculative.ngram_w import NgramW
            return NgramW
        if self.is_eagle() and cfg.enable_multi_layer_eagle:
            from sglang.srt.speculative.ml_eagle_w import MultiLayerEagleW
            return MultiLayerEagleW
        elif self.is_eagle():
            from sglang.srt.speculative.eagle_w import EagleW
            return EagleW
""",
            },
        )
        rep = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/extra_attn.py",),
            arch="V3ForCausalLM",
            attn_backend="gamma",
            spec="EAGLE3",
            cache_path=self.cache,
        )
        # 1. Pure inherited __init__ + self.model_cls + self.decoder_layer_cls + inherits_unmodified forward
        m = rep.groups["model"]
        self.assertIn(
            ("python/sglang/srt/models/v2_base.py", "V2Backbone"),
            {(x.path, x.symbol) for x in m.selected},
        )
        self.assertIn(
            ("python/sglang/srt/models/v2_base.py", "V2Layer"),
            {(x.path, x.symbol) for x in m.selected},
        )
        shared = {(x.symbol, x.relation) for x in m.shared_dependencies}
        self.assertIn(("V2ForCausalLM.__init__", "inherits_unmodified_init"), shared)
        self.assertIn(("V2ForCausalLM.forward", "inherits_unmodified"), shared)
        focus_summary = rep.to_summary()
        self.assertIn("[Confirmed (Static)]", focus_summary)
        self.assertNotIn("\n[Confirmed] (", focus_summary)

        # 2. Early-return `not (_is_alt)` propagation + tuple-unpack `get_cap()[0]`
        at = rep.groups["attention_backend"]
        by_sym = {c.symbol: c for c in at.candidates}
        self.assertEqual(by_sym["GammaAltBackend"].condition, "_is_alt")
        self.assertEqual(by_sym["GammaBackend"].condition, "not (_is_alt)")
        self.assertTrue(
            any(u.expr == "get_cap()[0]" for u in at.unconfirmed_conditions)
        )

        # 3. Speculative group folds NgramW and retains both Eagle workers with cfg.enable_multi_layer_eagle unconfirmed
        sp = rep.groups["speculative"]
        self.assertEqual(
            {c.symbol for c in sp.candidates}, {"EagleW", "MultiLayerEagleW"}
        )
        self.assertEqual([f.symbol for f in sp.folded_branches], ["NgramW"])
        self.assertTrue(
            any(
                u.expr == "cfg.enable_multi_layer_eagle"
                for u in sp.unconfirmed_conditions
            )
        )
        # Confirming cfg.enable_multi_layer_eagle=False collapses directly to EagleW
        rep2 = analyze_focus(
            self.root,
            spec="EAGLE3",
            confirmed={"cfg.enable_multi_layer_eagle": False},
            cache_path=self.cache,
        )
        sp2 = rep2.groups["speculative"]
        self.assertIn("EagleW", {x.symbol for x in sp2.selected})
        self.assertEqual(sp2.candidates, [])
        self.assertIn("MultiLayerEagleW", {f.symbol for f in sp2.folded_branches})

    def test_focus_soundness_regressions_a1_to_a16(self) -> None:
        # A1: Zero backslashes inside f-string expressions across entire hamlets/ package (Python 3.11 compat)
        import ast as _ast

        hamlets_dir = Path(__file__).resolve().parents[1] / "hamlets"
        for pyf in sorted(hamlets_dir.rglob("*.py")):
            src = pyf.read_text(encoding="utf-8")
            tree = _ast.parse(src, filename=str(pyf))
            for node in _ast.walk(tree):
                if isinstance(node, _ast.JoinedStr):
                    for val in node.values:
                        if isinstance(val, _ast.FormattedValue):
                            seg = _ast.get_source_segment(src, val.value) or ""
                            self.assertNotIn(
                                "\\",
                                seg,
                                f"Python 3.11 f-string backslash in {pyf}:{val.lineno}: {seg}",
                            )

        # A2: role_switch omitted (UNKNOWN) must NOT fold alternate PD role
        rep_rs_unk = analyze_focus(
            self.root, role="decode", pp_size=1, overlap=False, cache_path=self.cache
        )
        sc = rep_rs_unk.groups["scheduler"]
        self.assertEqual(sc.selected, [])
        cand_syms = {c.symbol for c in sc.candidates}
        self.assertIn("DecodeMixin.event_loop_normal_disagg_decode", cand_syms)
        self.assertIn("PrefillMixin.event_loop_normal_disagg_prefill", cand_syms)
        self.assertIn("run_event_loop_supervisor", cand_syms)

        # A3: assert evaluating to FALSE folds subsequent backend construction
        rep_assert = analyze_focus(
            self.root,
            attn_backend="alpha",
            confirmed={"runner.model_config.is_encoder_decoder": True},
            cache_path=self.cache,
        )
        at = rep_assert.groups["attention_backend"]
        self.assertEqual([x.symbol for x in at.selected], ["create_alpha_backend"])
        self.assertEqual([f.symbol for f in at.folded_branches], ["AlphaAttnBackend"])
        self.assertTrue(any("Precondition failed" in n for n in at.notes))

        # A8 + A11: local shadowing, Python BoolOp value semantics, Enum class isolation, if/else early-return merge
        _write_files(
            self.root,
            {
                "python/sglang/srt/layers/attention/branch_a.py": "class BranchA:\n    pass\n",
                "python/sglang/srt/layers/attention/branch_b.py": "class BranchB:\n    pass\n",
                "python/sglang/srt/layers/attention/branch_c.py": "class BranchC:\n    pass\n",
                "python/sglang/srt/layers/attention/sound_attn.py": """\
def register_attention_backend(name):
    def dec(fn):
        return fn
    return dec

class EnumOne:
    X = "x"

class EnumTwo:
    X = "x"

@register_attention_backend("merge_test")
def create_merge(runner):
    if unk_flag:
        from sglang.srt.layers.attention.branch_a import BranchA
        return BranchA(runner)
    else:
        y = 1
    from sglang.srt.layers.attention.branch_b import BranchB
    return BranchB(runner)

@register_attention_backend("shadow_test")
def create_shadow(runner):
    overlap = False
    if overlap:
        from sglang.srt.layers.attention.branch_a import BranchA
        return BranchA(runner)
    if (0 or 2) == 2:
        from sglang.srt.layers.attention.branch_b import BranchB
        return BranchB(runner)
    from sglang.srt.layers.attention.branch_c import BranchC
    return BranchC(runner)
""",
                # A10: Diamond super() uses concrete receiver MRO + direct Base.forward(self, x) delegation
                "python/sglang/srt/models/diamond_m.py": """\
class ObjBase:
    def __init__(self):
        pass
    def forward(self, x):
        return x

class LeftBase(ObjBase):
    def __init__(self):
        super().__init__()

class RightBase(ObjBase):
    def __init__(self):
        pass

class DiamondModel(LeftBase, RightBase):
    def forward(self, x):
        return ObjBase.forward(self, x)

EntryClass = DiamondModel
""",
                # A9: 6-level nested __init__ construction with outermost False must be folded
                "python/sglang/srt/models/deep_nest.py": """\
class HiddenSub:
    pass

class DeepNestModel:
    def __init__(self):
        if outer_flag:
            if f2:
                if f3:
                    if f4:
                        if f5:
                            if f6:
                                self.sub = HiddenSub()

EntryClass = DeepNestModel
""",
                # A15: Same model migrating from static EntryClass to dynamic rebinding in same module
                "python/sglang/srt/models/rebind_entry.py": """\
class RebindModel:
    pass

EntryClass = [RebindModel]
EntryClass = build_dynamic_entry()
""",
            },
        )
        # A8: BranchB after `if unk: return BranchA else: y=1` MUST be candidate (NOT selected)
        rep_m = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/sound_attn.py",),
            attn_backend="merge_test",
            cache_path=self.cache,
        )
        self.assertEqual(
            [x.symbol for x in rep_m.groups["attention_backend"].selected],
            ["create_merge"],
        )
        self.assertEqual(
            {c.symbol for c in rep_m.groups["attention_backend"].candidates},
            {"BranchA", "BranchB"},
        )

        # A11: local `overlap = False` shadows global `overlap=True`, and `(0 or 2) == 2` selects BranchB and folds BranchC
        rep_s = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/sound_attn.py",),
            overlap=True,
            attn_backend="shadow_test",
            cache_path=self.cache,
        )
        self.assertIn(
            "BranchB", {x.symbol for x in rep_s.groups["attention_backend"].selected}
        )
        self.assertIn(
            "BranchA",
            {f.symbol for f in rep_s.groups["attention_backend"].folded_branches},
        )
        self.assertIn(
            "BranchC",
            {f.symbol for f in rep_s.groups["attention_backend"].folded_branches},
        )

        # A10: DiamondModel inheriting LeftBase.__init__ -> super().__init__() resolves to RightBase.__init__, not ObjBase.__init__,
        # AND explicit `ObjBase.forward(self, x)` is recorded as delegates_to_base (NOT excluded_override)
        rep_d = analyze_focus(self.root, arch="DiamondModel", cache_path=self.cache)
        md = rep_d.groups["model"]
        shared_d = {(x.symbol, x.relation) for x in md.shared_dependencies}
        self.assertIn(("RightBase.__init__", "inherits_super_init"), shared_d)
        self.assertIn(("ObjBase.forward", "delegates_to_base"), shared_d)
        self.assertFalse(
            any(x.symbol == "ObjBase.forward" for x in md.excluded_overrides)
        )

        # A9: 6-level nested __init__ with outer_flag=False folds HiddenSub cleanly
        rep_dn = analyze_focus(
            self.root,
            arch="DeepNestModel",
            confirmed={
                "outer_flag": False,
                "f2": True,
                "f3": True,
                "f4": True,
                "f5": True,
                "f6": True,
            },
            cache_path=self.cache,
        )
        self.assertNotIn(
            "HiddenSub", {x.symbol for x in rep_dn.groups["model"].selected}
        )
        self.assertIn(
            "HiddenSub", {f.symbol for f in rep_dn.groups["model"].folded_branches}
        )

        # A12 + A13 + A15 + N6: explicit None and _flag preserved; unconditional dynamic rebinding clears static selected; tiny cap
        rep_rb = analyze_focus(
            self.root,
            arch="RebindModel",
            confirmed={"_custom_flag": False, "hook()": None},
            cache_path=self.cache,
        )
        self.assertIn("_custom_flag", rep_rb.deployment["confirmed"])
        self.assertIn("hook()", rep_rb.deployment["confirmed"])
        self.assertIsNone(rep_rb.deployment["confirmed"]["hook()"])
        # N6 negative assertion: overwritten static EntryClass MUST NOT appear in selected!
        self.assertEqual(rep_rb.groups["model"].selected, [])
        self.assertTrue(
            any(
                u.kind == "dynamic_registry" and u.path.endswith("rebind_entry.py")
                for u in rep_rb.unresolved
            )
        )
        tiny = rep_rb.to_agent_brief(max_bytes=24)
        self.assertLessEqual(len(tiny.encode("utf-8")), 24)

    def test_focus_soundness_r2_n1_to_n7_negative_assertions(self) -> None:
        _write_files(
            self.root,
            {
                # N1: make_layers(n, lambda: LayerCls(...)) must discover LayerCls + its children
                "python/sglang/srt/models/factory_layer_m.py": """\
class FactoryAttn:
    pass

class FactoryLayer:
    def __init__(self):
        self.self_attn = FactoryAttn()

class FactoryBackbone:
    def __init__(self):
        self.layers = make_layers(4, lambda idx, prefix: FactoryLayer())

class FactoryForCausalLM:
    def __init__(self):
        self.model = FactoryBackbone()

EntryClass = FactoryForCausalLM
""",
                # N3: ternary self.model = self.a_cls() if flag else self.b_cls() must NEVER select folded B
                "python/sglang/srt/models/ternary_m.py": """\
class OptA:
    pass

class OptB:
    pass

class TernaryModel:
    a_cls = OptA
    b_cls = OptB
    def __init__(self):
        self.model = self.a_cls() if pick_a else self.b_cls()

EntryClass = TernaryModel
""",
                # N2 + N4: compound `not H and E` negation, nested early return, `(unknown or 2) == 2`
                "python/sglang/srt/layers/attention/n4_a.py": "class N4A:\n    pass\n",
                "python/sglang/srt/layers/attention/n4_b.py": "class N4B:\n    pass\n",
                "python/sglang/srt/layers/attention/n4_attn.py": """\
def register_attention_backend(name):
    def dec(fn):
        return fn
    return dec

@register_attention_backend("nested_ret")
def create_nested_ret(runner):
    if enabled:
        if unk_inner:
            from sglang.srt.layers.attention.n4_a import N4A
            return N4A(runner)
    from sglang.srt.layers.attention.n4_b import N4B
    return N4B(runner)

@register_attention_backend("unk_or_two")
def create_unk_or_two(runner):
    if (unk_val or 2) == 2:
        from sglang.srt.layers.attention.n4_a import N4A
        return N4A(runner)
    from sglang.srt.layers.attention.n4_b import N4B
    return N4B(runner)

@register_attention_backend("cond_assert")
def create_cond_assert(runner):
    if _is_alt_hw:
        assert hw_ver == 3
        from sglang.srt.layers.attention.n4_a import N4A
        return N4A(runner)
    from sglang.srt.layers.attention.n4_b import N4B
    return N4B(runner)
""",
            },
        )
        # N1: FactoryLayer and FactoryAttn discovered through make_layers lambda
        rep_n1 = analyze_focus(
            self.root, arch="FactoryForCausalLM", cache_path=self.cache
        )
        sel_n1 = {x.symbol for x in rep_n1.groups["model"].selected}
        self.assertTrue(
            {"FactoryForCausalLM", "FactoryBackbone", "FactoryLayer", "FactoryAttn"}
            <= sel_n1
        )

        # N3: pick_a=True selects OptA and folds OptB — OptB MUST NOT appear in selected!
        rep_n3 = analyze_focus(
            self.root,
            arch="TernaryModel",
            confirmed={"pick_a": True},
            cache_path=self.cache,
        )
        self.assertIn("OptA", {x.symbol for x in rep_n3.groups["model"].selected})
        self.assertNotIn("OptB", {x.symbol for x in rep_n3.groups["model"].selected})
        self.assertIn(
            "OptB", {f.symbol for f in rep_n3.groups["model"].folded_branches}
        )

        # N4 (nested early return): enabled=True, unk_inner=UNKNOWN -> N4B MUST be candidate, NOT selected!
        rep_nr = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/n4_attn.py",),
            attn_backend="nested_ret",
            confirmed={"enabled": True},
            cache_path=self.cache,
        )
        self.assertNotIn(
            "N4B", {x.symbol for x in rep_nr.groups["attention_backend"].selected}
        )
        self.assertEqual(
            {c.symbol for c in rep_nr.groups["attention_backend"].candidates},
            {"N4A", "N4B"},
        )

        # N4 (`(unk_val or 2) == 2`): MUST stay UNKNOWN -> N4A MUST NOT be folded!
        rep_u2 = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/n4_attn.py",),
            attn_backend="unk_or_two",
            cache_path=self.cache,
        )
        self.assertEqual(
            {c.symbol for c in rep_u2.groups["attention_backend"].candidates},
            {"N4A", "N4B"},
        )
        self.assertEqual(rep_u2.groups["attention_backend"].folded_branches, [])

        # N5: `--set scheduler.server_args.enable_pd_role_switch=false` folds Prefill cleanly;
        # `--set scheduler.disaggregation_mode=decode` without role_switch preserves Prefill candidate
        rep_n5a = analyze_focus(
            self.root,
            role="decode",
            pp_size=1,
            overlap=False,
            confirmed={"scheduler.server_args.enable_pd_role_switch": False},
            cache_path=self.cache,
        )
        self.assertEqual(
            [x.symbol for x in rep_n5a.groups["scheduler"].selected],
            ["DecodeMixin.event_loop_normal_disagg_decode"],
        )
        self.assertEqual(rep_n5a.groups["scheduler"].candidates, [])

        rep_n5b = analyze_focus(
            self.root,
            pp_size=1,
            overlap=False,
            confirmed={"scheduler.disaggregation_mode": "decode"},
            cache_path=self.cache,
        )
        self.assertEqual(rep_n5b.groups["scheduler"].selected, [])
        self.assertIn(
            "PrefillMixin.event_loop_normal_disagg_prefill",
            {c.symbol for c in rep_n5b.groups["scheduler"].candidates},
        )

        # N7: conditional assert failure in `_is_alt_hw` branch carries branch prefix (not global failure)
        rep_n7 = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/n4_attn.py",),
            attn_backend="cond_assert",
            confirmed={"hw_ver": 9},
            cache_path=self.cache,
        )
        at7 = rep_n7.groups["attention_backend"]
        self.assertTrue(any("Under branch `_is_alt_hw`" in n for n in at7.notes))
        self.assertIn("N4B", {c.symbol for c in at7.candidates})
        self.assertIn("N4A", {f.symbol for f in at7.folded_branches})

    def test_focus_soundness_r3_p1_1_to_p1_4_negative_assertions(self) -> None:
        _write_files(
            self.root,
            {
                # P1-1: uninvoked lambda and empty list comprehension must NOT be selected
                "python/sglang/srt/models/lazy_comp_m.py": """\
class UninvokedCls:
    pass

class EmptyCompCls:
    pass

class LazyCompModel:
    def __init__(self):
        self.factory = lambda: UninvokedCls()
        self.layers = [EmptyCompCls() for i in []]

EntryClass = LazyCompModel
""",
                # P1-2 & P1-4: double-unknown nested early exit + IntEnum(OFF=0) truthiness & int comparison
                "python/sglang/srt/layers/attention/r3_a.py": "class R3A:\n    pass\n",
                "python/sglang/srt/layers/attention/r3_b.py": "class R3B:\n    pass\n",
                "python/sglang/srt/layers/attention/r3_attn.py": """\
from enum import IntEnum

def register_attention_backend(name):
    def dec(fn):
        return fn
    return dec

class GateMode(IntEnum):
    OFF = 0
    ON = 1

@register_attention_backend("double_unk")
def create_double_unk(runner):
    if unk_outer:
        if unk_inner:
            from sglang.srt.layers.attention.r3_a import R3A
            return R3A(runner)
    from sglang.srt.layers.attention.r3_b import R3B
    return R3B(runner)

@register_attention_backend("int_enum_test")
def create_int_enum_test(runner):
    if GateMode.OFF:
        from sglang.srt.layers.attention.r3_a import R3A
        return R3A(runner)
    if GateMode.OFF == 0:
        from sglang.srt.layers.attention.r3_b import R3B
        return R3B(runner)
    from sglang.srt.layers.attention.r3_a import R3A
    return R3A(runner)
""",
                # P1-3: conditional static rebinding downgrades prior static entry; unconditional static rebinding resets prior conditional dynamic
                "python/sglang/srt/models/cond_static_rebind.py": """\
class ModelA:
    pass

class ModelB:
    pass

EntryClass = [ModelA]
if some_flag:
    EntryClass = [ModelB]
""",
                "python/sglang/srt/models/reset_rebind.py": """\
class ModelFinal:
    pass

if some_flag:
    EntryClass = make_dyn()
EntryClass = [ModelFinal]
""",
            },
        )
        # P1-1: neither UninvokedCls nor EmptyCompCls may appear in selected
        rep_p1 = analyze_focus(self.root, arch="LazyCompModel", cache_path=self.cache)
        sel_p1 = {x.symbol for x in rep_p1.groups["model"].selected}
        self.assertNotIn("UninvokedCls", sel_p1)
        self.assertNotIn("EmptyCompCls", sel_p1)
        self.assertIn(
            "EmptyCompCls", {f.symbol for f in rep_p1.groups["model"].folded_branches}
        )

        # P1-2: double-unknown nested early exit -> R3B MUST be candidate, NOT selected!
        rep_p2 = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r3_attn.py",),
            attn_backend="double_unk",
            cache_path=self.cache,
        )
        at_p2 = rep_p2.groups["attention_backend"]
        self.assertNotIn("R3B", {x.symbol for x in at_p2.selected})
        self.assertNotIn("R3B", {f.symbol for f in at_p2.folded_branches})
        self.assertEqual({c.symbol for c in at_p2.candidates}, {"R3A", "R3B"})

        # P1-3a: conditional static override downgrades ModelA to candidate (NOT selected!)
        rep_p3a = analyze_focus(self.root, arch="ModelA", cache_path=self.cache)
        self.assertEqual(rep_p3a.groups["model"].selected, [])
        self.assertIn("ModelA", {c.symbol for c in rep_p3a.groups["model"].candidates})

        # P1-3b: unconditional static assignment after conditional dynamic restores ModelFinal as selected
        # AND clears stale dynamic_registry unresolved items from reset_rebind.py!
        rep_p3b = analyze_focus(self.root, arch="ModelFinal", cache_path=self.cache)
        self.assertIn(
            "ModelFinal", {x.symbol for x in rep_p3b.groups["model"].selected}
        )
        self.assertFalse(any("reset_rebind.py" in u.path for u in rep_p3b.unresolved))

        # P1-4: IntEnum GateMode.OFF == 0 is True, truthiness of GateMode.OFF is False -> R3B selected, R3A folded!
        rep_p4 = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r3_attn.py",),
            attn_backend="int_enum_test",
            cache_path=self.cache,
        )
        at_p4 = rep_p4.groups["attention_backend"]
        self.assertIn("R3B", {x.symbol for x in at_p4.selected})
        self.assertNotIn("R3A", {x.symbol for x in at_p4.selected})
        self.assertIn("R3A", {f.symbol for f in at_p4.folded_branches})

    def test_focus_soundness_r4_comprehension_shadowing_stage_facts_precedence_and_intenum_membership(
        self,
    ) -> None:
        _write_files(
            self.root,
            {
                "python/sglang/srt/models/r4_shadow.py": """\
class ShadowLocalLayer:
    pass

class ShadowConfLayer:
    pass

class RealLayer:
    pass

class StageFactsOnly:
    pass

class R4Model:
    def __init__(self, config):
        m = 0
        self.layers_local = [ShadowLocalLayer() for m in [1] for i in range(m)]
        self.layers_conf = [ShadowConfLayer() for n in [1] for i in range(n)]
        self.pp_layers = make_layers(
            2,
            lambda idx, prefix: RealLayer(),
            stage_facts=lambda idx: StageFactsOnly(),
        )

EntryClass = [R4Model]
""",
                "python/sglang/srt/layers/attention/r4_attn.py": """\
from enum import IntEnum, StrEnum

class GateMode(IntEnum):
    OFF = 0
    DISABLED = 0
    ON = 1
    DYN = compute_runtime_mode()

class StrMode(StrEnum):
    UPPER = "X"
    LOWER = "x"
    DYN = compute_str_mode()

class PrecA: pass
class PrecB: pass
class MemHit: pass
class BoolHit: pass
class DynHit: pass
class AliasHit: pass
class CaseMiss: pass
class CaseOk: pass
class StrDynHit: pass

@register_attention_backend("r4_prec")
def create_r4_prec(runner):
    if outer:
        if inner:
            return PrecA()
    if flag:
        return PrecB()

@register_attention_backend("r4_enum_in")
def create_r4_enum_in(runner):
    if GateMode.OFF in (0, 1):
        return MemHit()
    return PrecA()

@register_attention_backend("r4_enum_bool")
def create_r4_enum_bool(runner):
    if GateMode.OFF == False:
        return BoolHit()
    return PrecA()

@register_attention_backend("r4_enum_dyn")
def create_r4_enum_dyn(runner):
    if GateMode.DYN == 0:
        return DynHit()
    return PrecA()

@register_attention_backend("r4_enum_alias_is")
def create_r4_enum_alias_is(runner):
    if GateMode.OFF is GateMode.DISABLED:
        return AliasHit()
    return PrecA()

@register_attention_backend("r4_strenum_case")
def create_r4_strenum_case(runner):
    if StrMode.UPPER is StrMode.LOWER or StrMode.UPPER == StrMode.LOWER:
        return CaseMiss()
    return CaseOk()

@register_attention_backend("r4_strenum_dyn")
def create_r4_strenum_dyn(runner):
    if StrMode.DYN == "x":
        return StrDynHit()
    return CaseOk()
""",
            },
        )
        # R4-1: Comprehension-local shadowing must NOT fold either local-shadowed or confirmed-shadowed layer;
        # stage_facts lambda must NOT be expanded
        rep_m = analyze_focus(
            self.root, arch="R4Model", confirmed={"n": 0}, cache_path=self.cache
        )
        m = rep_m.groups["model"]
        folded_m = {f.symbol for f in m.folded_branches}
        cand_m = {c.symbol for c in m.candidates}
        self.assertNotIn("ShadowLocalLayer", folded_m)
        self.assertNotIn("ShadowConfLayer", folded_m)
        self.assertIn("ShadowLocalLayer", cand_m)
        self.assertIn("ShadowConfLayer", cand_m)
        self.assertIn("RealLayer", {x.symbol for x in m.selected})
        self.assertNotIn("StageFactsOnly", {x.symbol for x in m.selected})
        self.assertNotIn("StageFactsOnly", cand_m)

        # R4-2: Disjunctive fallthrough conjoined with `flag` must parenthesize top-level `or`
        rep_prec = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_prec",
            cache_path=self.cache,
        )
        at_prec = rep_prec.groups["attention_backend"]
        self.assertNotIn("PrecB", {x.symbol for x in at_prec.selected})
        self.assertNotIn("PrecB", {f.symbol for f in at_prec.folded_branches})
        prec_b = {c.symbol: c for c in at_prec.candidates}["PrecB"]
        # Verify truth value under outer=True, inner=False, flag=False is strictly False!
        self.assertFalse(
            bool(
                eval(
                    prec_b.condition,
                    {"__builtins__": {}},
                    {"outer": True, "inner": False, "flag": False},
                )
            )
        )
        self.assertTrue(
            bool(
                eval(
                    prec_b.condition,
                    {"__builtins__": {}},
                    {"outer": True, "inner": False, "flag": True},
                )
            )
        )

        # R4-3a: IntEnum membership `GateMode.OFF in (0, 1)` -> True (MemHit selected, NOT folded)
        rep_in = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_enum_in",
            cache_path=self.cache,
        )
        at_in = rep_in.groups["attention_backend"]
        self.assertIn("MemHit", {x.symbol for x in at_in.selected})
        self.assertNotIn("MemHit", {f.symbol for f in at_in.folded_branches})
        self.assertIn("PrecA", {f.symbol for f in at_in.folded_branches})

        # R4-3b: IntEnum equality with bool `GateMode.OFF == False` -> True (BoolHit selected, NOT folded)
        rep_bool = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_enum_bool",
            cache_path=self.cache,
        )
        at_bool = rep_bool.groups["attention_backend"]
        self.assertIn("BoolHit", {x.symbol for x in at_bool.selected})
        self.assertNotIn("BoolHit", {f.symbol for f in at_bool.folded_branches})

        # R4-3c: Unresolved IntEnum member must stay UNKNOWN (DynHit candidate, neither selected nor folded)
        rep_dyn = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_enum_dyn",
            cache_path=self.cache,
        )
        at_dyn = rep_dyn.groups["attention_backend"]
        self.assertNotIn("DynHit", {x.symbol for x in at_dyn.selected})
        self.assertNotIn("DynHit", {f.symbol for f in at_dyn.folded_branches})
        self.assertEqual({c.symbol for c in at_dyn.candidates}, {"DynHit", "PrecA"})

        # R4-3d: IntEnum alias identity `GateMode.OFF is GateMode.DISABLED` -> True (AliasHit selected, NOT folded)
        rep_alias = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_enum_alias_is",
            cache_path=self.cache,
        )
        at_alias = rep_alias.groups["attention_backend"]
        self.assertIn("AliasHit", {x.symbol for x in at_alias.selected})
        self.assertNotIn("AliasHit", {f.symbol for f in at_alias.folded_branches})
        self.assertIn("PrecA", {f.symbol for f in at_alias.folded_branches})

        # R4-3e: StrEnum case-sensitive comparison (`"X" is "x"` and `"X" == "x"` are both False!)
        rep_case = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_strenum_case",
            cache_path=self.cache,
        )
        at_case = rep_case.groups["attention_backend"]
        self.assertIn("CaseOk", {x.symbol for x in at_case.selected})
        self.assertNotIn("CaseMiss", {x.symbol for x in at_case.selected})
        self.assertIn("CaseMiss", {f.symbol for f in at_case.folded_branches})

        # R4-3f: Dynamic StrEnum member without static literal must stay UNKNOWN
        rep_sdyn = analyze_focus(
            self.root,
            extra_attn_registries=("python/sglang/srt/layers/attention/r4_attn.py",),
            attn_backend="r4_strenum_dyn",
            cache_path=self.cache,
        )
        at_sdyn = rep_sdyn.groups["attention_backend"]
        self.assertNotIn("StrDynHit", {x.symbol for x in at_sdyn.selected})
        self.assertNotIn("StrDynHit", {f.symbol for f in at_sdyn.folded_branches})
        self.assertEqual(
            {c.symbol for c in at_sdyn.candidates}, {"StrDynHit", "CaseOk"}
        )


if __name__ == "__main__":
    unittest.main()
