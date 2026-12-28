"""Independent MODE library for spreading the two core width changes over three steps."""

from itertools import product

from sections import CACHE, CASES, filename, gaps, generate

# Format per step is (upper-right width, height, upper-left width, lower-right width).
# Include the unmodified P transition for an independent check of geometry and modes.
STAGES = [
    list(product([145], [180], [180, 190, 200], [180, 170])),
    list(product([110], [180], [180, 195, 205, 215, 225], [180, 170, 160])),
    list(product([80], [180], [180, 210, 220, 230, 240], [180, 170, 160, 150, 140])),
]
STAIRS = [v for stage in STAGES for v in stage]
CORES = list(product([230, 235, 240], [140, 145, 150, 155, 160, 165]))
POINTS = sorted(
    map(gaps, CASES),
    key=lambda p: (
        p[:3] not in [(-2, 50, 52), (2, 52, 50), (0, 50, 50)],
        p[-1] == 1550,
    ),
)
ROOT = CACHE / "graded"


def path(pt):
    return ROOT / filename(pt).name


if __name__ == "__main__":
    generate([(path(pt), pt) for pt in POINTS], STAIRS, CORES)
