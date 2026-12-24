"""Paired R223 closed-loop evaluation. No learning or retry on held-out flights."""

from benchmarks.flight221_run import main
from benchmarks.flight222_run import GroupTrace
from experiments.flight223_feedback import feedback


class Trace223(GroupTrace):
    extra_metrics = GroupTrace.extra_metrics + (
        "rotation_rows",
        "rotation_hits",
        "group_rechecks",
        "velocity_rows",
        "velocity_path_hits",
        "position_rows",
        "direct_rows",
        "linked_targets",
        "conditional_routes",
        "value_input_rows",
        "x_vertices",
        "v_vertices",
        "r_vertices",
        "deferred_witnesses",
        "fine_factor_layers",
        "coarse_factor_layers",
    )

    def _build_levels(self, previous, credits, alternative_level):
        n = len(credits)
        graphs, path, rescan = super()._build_levels(previous, credits, alternative_level)
        row = self.trace_rows[-1][-1]
        row["registered"] = len(self.boundary._states)
        row["width_C"] = self.C.embed.in_features
        row["credit_rows"] = [len(c.features.entries) for c in credits[n:]]
        row["choices"] = [len(c.heads) for c in credits[n:]]
        return graphs, path, rescan


if __name__ == "__main__":
    main(feedback, Trace223, "followup")
