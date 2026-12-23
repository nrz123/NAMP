"""Path reuse must preserve live arrivals, stopped mass, writes and decisions."""

import unittest
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from scipy.sparse import csr_matrix

from experiments.hover180 import CFG, Hover
from namp import RegionPlanner
from namp.coordinates import FineFrame
from namp.graph import DEAD, GOAL, REPEAT
from namp.regions import AnchorRegion
from namp.replay import ReusingModel, ReusingUpdates


def record(
    case,
    reuse,
    cfg=CFG,
    anchors=(),
    count=2,
    *,
    limit_by_span=True,
    center_on_state=True,
    replay_r213=False,
):
    env = Hover(case)
    p = RegionPlanner(
        env,
        cfg,
        anchors=anchors,
        reuse=reuse,
        limit_by_span=limit_by_span,
        center_on_state=center_on_state,
        replay_r213=replay_r213,
    )
    p.boundary.frame = FineFrame(
        [x["width"] for x in p.boundary.precision], p.boundary.frame.origin
    )
    log = []

    def capture(levels, g, phase):
        if phase != "begin" or g is not levels[-1]:
            return
        chains = {graph: z for (graph, _), z in p.chain_cache.items()}
        for graph in levels:
            chain = chains[graph]
            log.append(
                (
                    tuple(graph.exp),
                    tuple(graph.points),
                    dict(chain, selected=tuple(chain["selected"])),
                )
            )

    p.observe_backup = capture
    with patch.object(p.regions, "_store", wraps=p.regions._store) as writes:
        for _ in range(count):
            d = p.plan()
            log.append((d.action, d.candidates, d.passes, d.verification))
            p.execute(d)
            log.append((env.calls, env.s.tolist()))
        log.append(writes.call_args_list)
    return log, p.metrics


class ReuseTests(unittest.TestCase):
    def test_all_layers_and_region_writes(self):
        # Keep the two original fixed-chart fixtures. With moving charts the
        # latter never expands, so cover prior and prefix reuse on a third seed.
        self.check_reuse(192201, False, False)
        self.check_reuse(192211, True, False, replay_r213=True)
        self.check_reuse(192219, True, True)

    def check_reuse(self, seed, limited, centered, replay_r213=False):
        old, a = record(
            seed,
            False,
            limit_by_span=limited,
            center_on_state=centered,
            replay_r213=replay_r213,
        )
        new, b = record(
            seed, True, limit_by_span=limited, center_on_state=centered, replay_r213=replay_r213
        )
        self.assertEqual(len(old), len(new))
        for i, (x, y) in enumerate(zip(old, new, strict=True)):
            self.assertEqual(x, y, i)
        self.assertTrue(new[-1])
        for k in (
            "candidate_block_hits",
            "coarse_prefix_reused",
            "coarse_suffix_expanded",
            "prior_reused",
        ):
            self.assertGreater(b[k], 0)
        self.assertEqual(
            a["chain_expanded_nodes"], b["chain_expanded_nodes"] + b["coarse_prefix_reused"]
        )
        self.assertEqual(a["oracle_samples"], b["oracle_samples"])

    def test_absorbing_root_and_short_horizon(self):
        box = AnchorRegion((-1e10,) * 12, (1e10,) * 12, 0.5)
        for cfg, anchors in [(CFG, (box,)), (replace(CFG, depth=1, effect=0), ())]:
            old, _ = record(192202, False, cfg, anchors, 1)
            new, m = record(192202, True, cfg, anchors, 1)
            self.assertEqual(old, new)
            if anchors:
                self.assertEqual(m["coarse_prefix_reused"], 0)

    def test_first_mismatch_resumes_on_current_coarse_row(self):
        # Children 1 and 2 have merged. At that location the coarse policy
        # can select child 2 even though the lower path continued from 1.
        lower = dict(layers=[{i: 1.0} for i in (0, 1, 3)])
        rows = [
            [SimpleNamespace(action=("abstract", i), anchors=set()) for i in group]
            for group in [[0], [1, 2], [3]]
        ]
        for target, expected in [
            (("known", 0), REPEAT),
            (DEAD, DEAD),
            (GOAL, GOAL),
            (("unknown", (5,)), ("unknown", (5,))),
        ]:
            p = SimpleNamespace(metrics=Counter(), chain_cache={}, c=SimpleNamespace(depth=3))
            g = Mock(
                root=0,
                groups=[[0], [1, 2], [3]],
                points=[(0,), (1,), (2,)],
                rows=rows,
                lower_selected_rows=(0, 0, 0, 0),
            )
            g.advance_matrix = ReusingModel.advance_matrix.__get__(g)
            g.regions.anchor.return_value = None
            g.plan_select.return_value = (0, 1, 0)
            g.transitions.return_value = [(target, 1.0, None, None)]
            chain = ReusingModel.project_chain(g, p, lower)
            self.assertEqual(chain["events"], {expected: 1.0})
            self.assertEqual(chain["arrivals"], {0: 1.0, 1: 1.0})
            self.assertEqual(p.metrics["coarse_prefix_reused"], 1)
            g.transitions.assert_called_once_with(1, 1)

    def test_projected_cache_keeps_group_evidence_and_rewards(self):
        cache = ReusingUpdates()
        p = SimpleNamespace(c=CFG, layer_decay=0.95, gamma=0.98, metrics=Counter())
        edge = (("delta", (1,)), 1)

        def source():
            return SimpleNamespace(prob={edge: 1.0}, rewards={}, anchors=frozenset(), samples=1)

        rows = [source(), source()]
        projection = SimpleNamespace(lower=SimpleNamespace(rows=rows), label=lambda i, lab: lab)

        def get(children):
            return cache.bucket(p, projection, children, None)

        first = get([0, 1])
        self.assertIs(first, get([0, 1]))
        self.assertEqual(p.metrics["projected_rows_reused"], 2)
        rows[0].rewards[edge] = 0.5
        changed = get([0, 1])
        self.assertEqual(changed[0].rewards, {edge: 0.5})
        self.assertEqual(first[0].rewards, {})
        rows[1].prob = {(GOAL, 1): 1.0}
        rows[1].anchors = frozenset({17})
        group = get([0, 1])
        self.assertLess(group[0].support, 1.0)
        self.assertEqual(group[1].anchors, {17})
        self.assertEqual(get([0])[0].support, 1.0)
        rows[1].anchors = frozenset({18})
        self.assertEqual(get([0, 1])[1].anchors, {18})

    def test_exact_prior_inputs_and_lifetime(self):
        u = ReusingUpdates()
        c = Mock()
        c.prior.side_effect = lambda *a, **kw: torch.tensor([0.3, 0.7])
        p = SimpleNamespace(C=c, metrics=Counter())
        x = csr_matrix([[0.0, 1.0]])
        h = torch.tensor([0, 1])
        u.cached_prior(p, x, h).zero_()
        self.assertGreater(u.cached_prior(p, x.copy(), h)[0], 0)
        u.cached_prior(p, x, h.flip(0))
        u.cached_prior(p, 2 * x, h)
        u.cached_prior(p, csr_matrix([[1.0, 0.0]]), h)
        ReusingUpdates().cached_prior(p, x, h)
        self.assertEqual(c.prior.call_count, 5)
        self.assertEqual(p.metrics["prior_reused"], 1)
