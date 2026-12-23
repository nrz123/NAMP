"""R213 frozen evaluation. A task owns one restored tree and never updates it."""

from functools import partial

from experiments.flight213 import (
    ARMS,
    ROOT,
    Frozen,
    make,
    study,
)
from experiments.flight_evaluation import Geometry as Geometry
from experiments.flight_evaluation import (
    evaluate_flight,
    evaluate_shard,
    run_shards,
    shard_main,
)
from experiments.flight_evaluation import trace as trace


def flight(seed, task, arm, phase):
    p = make(seed, task, arm, Frozen)
    return evaluate_flight(p, seed, task, arm, study, geometry=True)


def run_stream(job):
    return evaluate_shard(job, study=study, flight=flight)


run = partial(run_shards, run_stream)

if __name__ == "__main__":
    shard_main(run, __doc__, ROOT, ARMS)
