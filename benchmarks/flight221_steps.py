"""Account separately for reachability, spatial reuse and differences at matched states."""

import argparse
from pathlib import Path

from benchmarks.flight221_run import ARMS
from benchmarks.flight221_verify import KEYS, save
from experiments.hover180 import read


def main(root):
    data = {}
    allrows = []
    for arm in ARMS:
        rows = []
        for s, t in KEYS:
            d = read(root / "trials" / arm / f"{s}_{t}.json.gz")
            data[arm, s, t] = d
            before = []
            for step, r in enumerate(d["log"], 1):
                c = [u["contacts"] for u in r["policy"]]
                hit = any(z[0] > 0 for k in c for z in k)
                upper = any(z[0] > 0 for k in c for z in k[1:])
                moved = any(z[0] > 0 and not z[1] for k in c for z in k[1:])
                fine = any(k[0][0] > 0 for k in c)
                before.append(hit)
                m = r["metrics"]
                rows.append(
                    dict(
                        arm=arm,
                        seed=s,
                        task=t,
                        step=step,
                        calls=r["calls"],
                        cpu=r["cpu"],
                        hit=int(hit),
                        coarse_hit=int(upper),
                        coarse_nonroot=int(moved),
                        fine_hit=int(fine),
                        coarse_only=int(upper and not fine),
                        first_positive=int(hit and sum(before) == 1),
                        levels=max(len(k) - 1 for k in c),
                        max_nodes=max(z[3] for k in c for z in k),
                        free_max_nodes=max(k[0][3] for k in c[:3]),
                        first_depth=c[0][0][2],
                        first_nodes=c[0][0][3],
                        first_width=r["policy"][0]["widths"][1]
                        if len(r["policy"][0]["widths"]) > 1
                        else 0,
                        velocity=m["velocity_hits"],
                        rechecks=m["velocity_rechecks"],
                        span_stops=m["span_stops"],
                        translated=m["translated_predictions"],
                        sources=m["geometry_sources"],
                        loops=m["removed_self_loops"],
                        partial=m["partial_self_loops"],
                        leaves=m["geometry_leaves"],
                        off_chain=m["off_chain_leaves"],
                    )
                )
        allrows.extend(rows)
    save(root / "steps.csv", allrows)
    pairs = []
    for ref in ("coarse", "off"):
        for s, t in KEYS:
            x = data[ref, s, t]
            y = data["split", s, t]
            a, b = x["log"], y["log"]
            common = list(zip(a, b))
            first = next(
                (i + 1 for i, (u, v) in enumerate(common) if u["action"] != v["action"]), None
            )
            common = common[:first]
            identical = [
                (u, v)
                for u, v in common
                if u["paths"] == v["paths"]
                and u["action"] == v["action"]
                and u["values"] == v["values"]
                and u["policy"] == v["policy"]
            ]
            pairs.append(
                dict(
                    reference=ref,
                    seed=s,
                    task=t,
                    ref_success=int(x["event"] == 1),
                    new_success=int(y["event"] == 1),
                    same_initial_steps=len(common),
                    first_different_action=first,
                    policies_equal=len(identical),
                    ref_calls=sum(u["calls"] for u, v in identical),
                    new_calls=sum(v["calls"] for u, v in identical),
                    saved=sum(u["calls"] - v["calls"] for u, v in identical),
                    reused=sum(v["metrics"]["translated_predictions"] for u, v in identical),
                    ref_cpu=sum(u["cpu"] for u, v in identical),
                    new_cpu=sum(v["cpu"] for u, v in identical),
                    reference_stop=(x["stop"] or {}).get("reason"),
                    stop=(y["stop"] or {}).get("reason"),
                )
            )
    save(root / "matched.csv", pairs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)
