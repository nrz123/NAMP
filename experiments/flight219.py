"""R219. Geometric actions and recursive dynamics, continuing the R218 A banks."""

from experiments import flight216, flight217, flight218
from experiments.flight_training import FlightStudy
from namp.recursive import use_recursive_actions

SOURCE = flight218.ROOT / "A"
TEST = range(219201, 219217)
ARMS = ("recursive",)


def config(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return flight218.config("A")


def flags(arm):
    return dict(
        **flight218.flags("A"),
        child_source="partition",
        child_score="Q",
        coarse_node_cap=config(arm).budget_cap,
        direct_interpolation=False,
    )


def make(
    seed,
    task,
    arm="recursive",
    cls=flight216.TimedTrain,
    *,
    translation_axes=(),
    translation_scope="all",
):
    config(arm)
    p = flight218.make(seed, task, "A", cls)
    p.arm = arm
    return use_recursive_actions(
        p,
        p.soft_policy.temperature,
        translation_axes=translation_axes,
        translation_scope=translation_scope,
    )


study = FlightStudy(
    ARMS,
    TEST,
    SOURCE,
    "A",
    config,
    make,
    previous_load=flight218.study.load,
    flags=flags,
    checkpoints=(),
    episode=flight217.episode,
)

if __name__ == "__main__":
    study.main(__doc__)
