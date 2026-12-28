"""Geometry gates shared by offline G1 expert labels and policy rollouts."""

from torch import Tensor


def _smoothstep(x: Tensor) -> Tensor:
    t = x.clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def hurdle_window_weight(
    rear: Tensor,
    front: Tensor,
    left_edge: Tensor,
    right_edge: Tensor,
    bottom: Tensor,
    *,
    enter_start: float = 0.30,
    enter_full: float = 0.14,
    exit_start: float = 0.12,
    exit_end: float = 0.24,
) -> Tensor:
    """Return a smooth [0, 1] hurdle-style blend weight for low floor bars.

    Keeps pure locomotion style farther than `enter_start` from the bar front
    edge, ramps smoothly to full hurdle style by `enter_full`, and fades back
    to locomotion once the rear foot clears `right_edge`.
    """
    if enter_start <= enter_full or exit_end <= exit_start:
        raise ValueError(
            "Expected enter_start > enter_full and exit_end > exit_start."
        )
    low = (bottom <= 0.60).to(dtype=front.dtype)
    enter = _smoothstep(
        (front - (left_edge - enter_start)) / (enter_start - enter_full)
    )
    leave = _smoothstep(((right_edge + exit_end) - rear) / (exit_end - exit_start))
    return low * enter * leave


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
