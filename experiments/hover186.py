"""R186. Compare R185 matrices, structural reuse and batched physical rollouts."""

from pathlib import Path

from experiments.hover185 import MODES, cli

CASES = range(186201, 186233)
ENGINES = ("matrix", "cached", "batch")
ROOT = Path(__file__).resolve().parents[1] / "portability186"

if __name__ == "__main__":
    cli(CASES, ENGINES, (*MODES, "all_main", "all_long"))
