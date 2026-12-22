"""Private simulator branches. Use sparse copies of the frozen PUCT node map."""

from contextlib import contextmanager
from copy import copy, deepcopy
from unittest.mock import patch

from experiments import flight200_pairs, flight203_pairs


class PrivateNodes(dict):
    """The parent is paused during a probe. Isolate restored flags on first access."""

    def __init__(self, parent):
        super().__init__()
        self.parent = parent

    def __contains__(self, k):
        return dict.__contains__(self, k) or k in self.parent

    def __missing__(self, k):
        item = copy(self.parent[k])
        self[k] = item
        return item


def shadow(p):
    # Same ownership as flight200_pairs.shadow, avoiding 30k node copies per branch.
    assert not p.explore
    memo = {id(getattr(p, k)): {} for k in ("row_cache", "fit_cache", "chain_cache")}
    memo[id(p.C)] = p.C
    memo[id(p.legacy)] = p.legacy
    memo[id(p.tree)] = PrivateNodes(p.tree)
    if p._decision_ticket is not None:
        memo[id(p._decision_ticket)] = p._decision_ticket
    for name in ("_states", "_identities", "_points", "_local"):
        obj = getattr(p.boundary, name)
        memo[id(obj)] = obj.copy()
    return deepcopy(p, memo)


@contextmanager
def copies():
    with (
        patch.object(flight200_pairs, "shadow", shadow),
        patch.object(flight203_pairs, "shadow", shadow),
    ):
        yield
