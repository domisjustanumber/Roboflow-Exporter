"""The comparison of each exported file with the original model, by "The comparison with the original" of `parity.md` of skellyspecs.

Three steps make it: `host` runs skellytracker, `reference` runs the upstream library, and `compare` compares them.
"""
import numpy as np

FLAT = {"op": "flat", "from": [], "size": [640, 480], "value": 114}
"""The made image with no detection."""
LOW_SCORE = 0.3
"""The steps store each row above this score. A row below `min_score` shows how far a row moved that only one side keeps."""


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """The sigmoid of the package, in float32. Its last bits are not those of `torch.sigmoid`."""
    return np.float32(1) / (np.float32(1) + np.exp(-logits))
