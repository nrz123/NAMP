"""Same three initial policies as R236, re-evaluated every step without NAMP."""

from benchmarks.flight235_reference import rolling
from namp.deadline import departures


def reserve(scene, cls, seed, task):
    yield from rolling(scene, cls, seed, task, policies=departures, arm="reserve")
