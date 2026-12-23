"""Frozen R222. Use the R221 execution meter, shared metrics and seed rotation."""

from benchmarks.flight221_run import Trace, main
from experiments.flight222 import study
from namp.search import chain_span


class GroupTrace(Trace):
    extra_metrics = (
        "factor_frontiers",
        "block_vertices",
        "pair_links",
        "triple_links",
        "conditional_skipped",
        "conditional_mass",
        "fine_build_budget_omitted_mass",
        "fine_build_repeat_mass",
    )

    def _build_levels(self, previous, credits, alternative_level):
        before = self.metrics["conditional_mass"]
        graphs, path, rescan = super()._build_levels(previous, credits, alternative_level)
        chains = {g: z for (g, _), z in self.chain_cache.items()}
        item = self.trace_rows[-1][-1]
        item["removed"] = self.metrics["conditional_mass"] - before
        item["mass"] = [[sum(layer.values()) for layer in chains[g]["layers"]] for g in graphs]
        item["span"] = chain_span(graphs[0], chains[graphs[0]])
        item["groups"] = [
            [
                len({q[:3] for q in g.points}),
                len({q[6:9] for q in g.points}),
                len({q[3:6] + q[9:] for q in g.points}),
                len({(q[:3], q[6:9]) for q in g.points}),
            ]
            for g in graphs
        ]
        return graphs, path, rescan


if __name__ == "__main__":
    main(study, GroupTrace, "training")
