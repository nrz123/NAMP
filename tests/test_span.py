"""Spacing must be supported by this pass and this axis, including alternate credits."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_root_coverage import Branches

from namp import Config, RegionPlanner, StateDomain, search
from namp.coordinates import FineFrame
from namp.domain import Grid
from namp.reuse import CachedUpdates
from namp.training import _identity, _restore, _snapshot


def graph(points, exp=None, grid=None):
    if exp is None:
        exp = [0] * len(points[0])
    return SimpleNamespace(
        points=points,
        exp=np.array(exp),
        regions=SimpleNamespace(field=SimpleNamespace(grid=grid)),
    )


def chain(*ids):
    return {"root": 0, "arrivals": dict.fromkeys((0, *ids), 1.0)}


class Span(unittest.TestCase):
    def test_strict_cell_thresholds_and_integer_coordinates(self):
        origin = 10**30
        for n, want in [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1), (5, 2), (99, 2)]:
            g = graph([(origin,), (origin - n,)], [2])
            self.assertEqual(search.span_limits(g, chain(1), 5).tolist(), [2 + want])

    def test_no_diameter_or_zero_mass_or_unvisited_nodes(self):
        g = graph([(4,), (2,), (6,), (44,), (77,)])
        c = chain(1, 2)
        c["arrivals"][3] = 0
        self.assertEqual(search.chain_span(g, c), (2,))
        self.assertEqual(search.span_limits(g, c, 3).tolist(), [0])

    def test_periodic_distance_uses_current_grid(self):
        grid = Grid(FineFrame((1,), (0,)), StateDomain(((0, 16),), periodic=(0,)))
        g = graph([(0,), (7,), (5,)], [1], grid)
        self.assertEqual(search.chain_span(g, chain(1)), (1,))
        self.assertEqual(search.chain_span(g, chain(2)), (3,))
        self.assertEqual(search.span_limits(g, chain(2), 4).tolist(), [2])

    def test_bounds_and_mixed_axis_menus(self):
        p = SimpleNamespace(d=4, c=Config(max_exp=5), successful_directions=[])
        g = graph([(0, 0, 0, 0), (2, 4, 8, -9)], [1, 1, 1, 3])
        caps = search.span_limits(g, chain(1), np.array([5, 5, 4, 3]))
        self.assertEqual(caps.tolist(), [1, 2, 3, 3])
        dirs = search.candidates(p, g.exp, limits=caps)
        self.assertIn([0, 1, 2, 0], dirs.tolist())
        self.assertIn([0, 0, 2, 0], dirs.tolist())
        self.assertTrue(np.all(g.exp + dirs <= caps))
        self.assertEqual(len(search.output_heads(dirs, g.exp < caps)), len(dirs))

    def test_cache_current_menu_and_alternative(self):
        p = RegionPlanner(Branches(9), Config(fit=False))
        self.assertTrue(p.limit_by_span)
        p.increment = CachedUpdates()
        g = graph([(0, 0), (5, 3), (1, 4), (2, 0)])
        credit = search.choose_direction(p, g, chain(1))
        self.assertIsNotNone(credit.reference)
        for choice in (credit, credit.alternative()):
            self.assertTrue(np.all(choice.direction <= [2, 1]))
        follow = search.choose_direction(p, g, chain(2))
        self.assertEqual(follow.direction.tolist(), [0, 1])
        self.assertIsNone(follow.reference)
        self.assertEqual(len(p.increment.slots), 2)
        with patch.object(p.C, "prior", side_effect=AssertionError):
            self.assertIsNone(search.choose_direction(p, g, chain(3)))
        self.assertIs(credit.node, search.choose_direction(p, g, chain(1)).node)
        credit.node.update(credit.target, 0.5)
        state = _snapshot(p, _identity(p), 0)
        other = RegionPlanner(Branches(9), Config(fit=False))
        _restore(other, state, _identity(other))
        replay = search.choose_direction(other, g, chain(1))
        self.assertEqual(replay.node.visits.sum().item(), 1)

    def test_root_intersection_can_still_occur_on_the_opposite_side(self):
        # A long negative displacement qualifies for doubling, even when the
        # positive anchor is on the other side of the root.
        from namp import AnchorRegion, RegionField

        field = RegionField(FineFrame((1,), (0,)), [AnchorRegion((0.6,), (0.9,), 1.0)])
        g = graph([(0,), (-3,)])
        self.assertEqual(search.span_limits(g, chain(1), 3).tolist(), [1])
        self.assertIsNone(field.view((0,)).anchor((0,)))
        self.assertEqual(field.view((1,)).anchor((0,)), 1)
