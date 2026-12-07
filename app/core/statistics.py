import math
from collections.abc import Sequence


def calculate_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Interpolate between neighboring ranks in ascending sample order."""
    if not sorted_values:
        return 0.0
    rank = (len(sorted_values) - 1) * percentile / 100
    lower = math.floor(rank)
    upper = math.ceil(rank)
    fraction = rank - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])
