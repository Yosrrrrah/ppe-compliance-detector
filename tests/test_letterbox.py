"""Verify the shared letterbox function remains identical to serving behavior."""

import numpy as np

from backend.app.inference import letterbox as backend_letterbox
from src.utils.letterbox import letterbox as shared_letterbox


def test_shared_and_backend_letterbox_match() -> None:
    """The serving and shared imports produce identical tensors and geometry."""
    image = np.arange(37 * 83 * 3, dtype=np.uint8).reshape((37, 83, 3))
    backend_result = backend_letterbox(image, size=96)
    shared_result = shared_letterbox(image, size=96)

    np.testing.assert_array_equal(shared_result[0], backend_result[0])
    assert shared_result[1:] == backend_result[1:]
    assert shared_result[0].shape == (96, 96, 3)
