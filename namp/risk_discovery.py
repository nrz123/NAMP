"""Reserve a deeper final joint value sweep for spatially separated hazards."""

from .adaptive_discovery import AdaptiveDiscovery
from .protected import allocation


def horizon(base, distance, spread, rho, supplemental):
    # No witness already buys the full configured search. Never reduce that.
    if not base:
        return None
    if distance > 4.0 or spread > 0.65:
        return 3, base[1], 8
    if base[2] > 1 or rho >= 0.35 or supplemental:
        return 2, base[1], 6
    return base


def schedule(p, graph, passes, attempts):
    if p.increment.original == (1, 2, 1):
        return None
    return allocation(p, graph, passes, attempts)


class LocalDiscovery(AdaptiveDiscovery):
    widen = False
    original = None
    final = None

    def screen(self, p):
        decision = super().screen(p)
        g = p.guidance
        p.audit["rho"] = g.rho
        z = p.audit.get("discovery")
        if z:
            self.original = self.limits
            self.last_pass = p.c.value_iterations
            d, spread = g.geometry(p.boundary.env.s)
            cap = horizon(self.original, d, spread, g.rho, z["extra"])
            self.final = cap if self.widen else self.original
            z.update(distance=d, spread=spread, final=self.final)
        return decision

    def begin(self):
        super().begin()
        if self.original is not None:
            self.limits = self.final if len(self.reach) >= self.last_pass else self.original


class RiskDiscovery(LocalDiscovery):
    widen = True
