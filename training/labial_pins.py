"""Verify the speech model used to measure aligned /p/ residuals."""
from hashlib import sha256
from pathlib import Path
import sys

if __package__:
    from . import phone_select, shape, tournament
else:
    import phone_select, shape, tournament


def verify(work):
    pins = shape.verify(work)
    pins["dynamic"] = sha256((work / "out/dynamic.json").read_bytes()).hexdigest()
    if (pins != tournament.load(tournament.HERE, "shape-shortlist")["sha256"] or
            sha256((work / "out/broad-net.json").read_bytes()).hexdigest() != phone_select.BROAD):
        raise ValueError("Unexpected speech models for /p/ training")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
