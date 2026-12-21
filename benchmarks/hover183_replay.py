"""Instrumented equivalence runs. Never use these process times in cost comparisons."""

from collections import Counter
from hashlib import sha256
from unittest.mock import patch

from experiments.hover183 import run
from namp import uncertainty
from namp.diffusion import ForwardChain
from namp.graph import Model
from namp.planner import Planner
from namp.training import _encode


def audit(c, method):
    # One ordered stream per property. A prefix is included even if a later
    # query reaches the call limit. No process deadline in these runs.
    hashes = {}
    counts = Counter()

    def feed(k, *items):
        h = hashes.setdefault(k, sha256())
        counts[k] += 1
        for x in items:
            data = x if isinstance(x, bytes) else _encode(x)
            h.update(len(data).to_bytes(8, "big"))
            h.update(data)

    attach = Planner.attach_values
    save = ForwardChain.save
    index = Model
    index_row = index._index_row
    charged = 0

    def charge(g, i, j, r):
        nonlocal charged
        charged += 1
        return index_row(g, i, j, r)

    def attached(p, g):
        value = attach(p, g)
        feed(
            "indices",
            g.points,
            g.groups,
            g.exp,
            g.offset,
            g.root,
            g._outside,
            g._dead,
            g.D.tobytes(),
            g.b.tobytes(),
            g.bonus.tobytes(),
            list(g.hints.items()),
        )
        # Hash each ordered row once, then hash the row hashes in graph order.
        rows = []
        for choices in g.rows:
            for r in choices:
                if not hasattr(r, "_audit"):
                    r._audit = sha256(
                        _encode(
                            [
                                r.action,
                                list(r.prob.items()),
                                list(r.validation.items()),
                                list(r.law.items()),
                                list(r.holdout.items()),
                                list(r.rewards.items()),
                                list(r.validation_rewards.items()),
                                r.samples,
                                r.inferred,
                                r.support,
                                r.cost,
                                sorted(r.anchors),
                                repr(list(r.front.items())),
                            ]
                        )
                    ).digest()
                rows.append(r._audit)
        feed("laws", b"".join(rows))
        counts["rows"] += len(rows)
        return value

    def saved(chain, p, g, chosen):
        result = save(chain, p, g, chosen)
        feed(
            "diffusions",
            g.exp,
            g.points,
            chosen,
            result["paths"],
            [list(x.items()) for x in result["layers"]],
            list(chain.arrivals.items()),
            list(chain.events.items()),
            repr(list(chain.front.items())),
            sorted(chain.anchors),
            chain.mass_error,
        )
        return result

    def backup(p, levels, g, phase):
        feed(
            "reverse",
            phase,
            g.exp,
            g.values().tobytes(),
            g.scores().tobytes(),
            list(g.store.items()),
            list(getattr(g, "variance", {}).items()),
        )
        if phase == "0":
            # The estimator also uses the held-out fine-scale law.
            q = [uncertainty.estimates(g, i, p.c, p.layer_decay) for i in range(g.n)]
            feed("scales", g.exp, g.points, q)
            counts["q"] += sum(map(len, q))

    with (
        patch.object(Planner, "attach_values", attached),
        patch.object(ForwardChain, "save", saved),
        patch.object(Planner, "observe_backup", backup, create=True),
        patch.object(index, "_index_row", charge),
    ):
        data = run(c, method, "audit")
    data.update(
        hashes={k: h.hexdigest() for k, h in hashes.items()}, counts=counts, indexed=charged
    )
    return data
