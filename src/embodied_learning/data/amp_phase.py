"""Geometry gates shared by offline G1 expert labels and policy rollouts."""

from torch import Tensor


def motion_window(
    root_x: Tensor,
    rear: Tensor,
    front: Tensor,
    left_edge: Tensor,
    right_edge: Tensor,
    bottom: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return roof and floor obstacle style masks in scene-local coordinates.

    A crouched head moves ahead of the pelvis. Keep the entire recovery phase
    in the roof context even after the head has cleared the far edge.
    """
    # Box center minus half-height can put a 1.32 m aperture one ULP below.
    overhead = (bottom > 0.60) & (bottom < 1.32 - 1e-6)
    roof = overhead & (root_x >= left_edge - 0.80) & (root_x <= right_edge + 0.50)
    low = (
        (bottom <= 0.60) & (front >= left_edge - 0.55) & (rear <= right_edge + 0.20)
    )
    return roof, low
