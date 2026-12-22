"""同一真实状态的单动作替换。所有探测均在闭环之外计费。"""

from dataclasses import replace

from experiments.flight197_run import flags
from experiments.flight200_pairs import alternative
from experiments.flight201 import stopping
from experiments.flight201_run import observed
from experiments.flight207_shadow import copies, shadow


def eligible(r):
    """最后一级不再选择方向。仅统计还能再扩张时已经达到的坐标数。"""
    for row in r["hits"]:
        seen = set()
        for pts in row[:-1]:
            seen.update(map(tuple, pts))
            if len(seen) >= 2:
                return True
    return False


def proposed(p):
    d, r = observed(p)
    state = p.boundary._states[p.root_predictions[d.action]]
    return r, state


class Probe:
    def __init__(self):
        self.seen = self.lost = False

    @copies()
    def step(self, p):
        prior = shadow(p)
        fine = shadow(p)
        fine.c = replace(fine.c, max_scales=1)
        ref, target = proposed(fine)
        hit = flags(ref)["fine"]
        first = hit and not self.seen and p.boundary.env.steps > 0
        loss = self.seen and not hit and not self.lost
        self.seen |= hit
        self.lost |= loss
        d, r = observed(p)
        # Test k2 only if a gate in the original plan would have stopped expansion.
        opts = {}
        if eligible(r):
            with stopping("k2"):
                alt, x = proposed(prior)
            assert alt["stops"]
            opts["k2"] = (alt, x)
        if first or loss:
            opts["first" if first else "loss"] = (ref, target)
        trials = {}
        for mode, (plan, successor) in opts.items():
            a = tuple(plan["action"])
            branch = None if a == d.action else alternative(p, a, successor)
            trials[mode] = dict(plan=plan, branch=branch)
        r["probe"] = dict(hit=hit, cpu=ref["cpu"], calls=ref["calls"], trials=trials)
        return d, r
