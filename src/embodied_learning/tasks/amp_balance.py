"""Terminal standing control for G1 specialists on straight, x-forward routes."""

from __future__ import annotations

import math

import torch
from torch import Tensor

# Rounded joint means of the last 100 frames of the train-only G1 guided bank.
STAND_REFERENCE = (
    -0.4352,
    -0.0664,
    0.0393,
    0.7661,
    -0.3925,
    0.0771,
    -0.4356,
    0.0666,
    -0.04,
    0.7658,
    -0.3919,
    -0.0776,
    0.0002,
    0.0,
    0.0594,
    0.1104,
    0.24,
    -0.0,
    0.7199,
    -0.0,
    -0.0,
    -0.0,
    0.1103,
    -0.2401,
    0.0,
    0.7199,
    -0.0,
    -0.0,
    0.0,
)


def parking_schedule(completed: int, origin: int) -> float:
    """Ramp the new policy input over 250 updates from the reviewed model."""
    return max(0.0, min(1.0, (completed - origin) / 250))


class Parking:
    """Debounce arrival and keep the active feedback controller in charge."""

    def __init__(self, n: int, device: torch.device, strength: float = 1.0):
        self.strength = strength
        self.full = torch.zeros(n, dtype=torch.bool, device=device)
        self.active = torch.zeros(n, dtype=torch.bool, device=device)
        self.blend = torch.zeros(n, device=device)
        self.previous_com = torch.zeros(n, 2, device=device)
        self.reference = torch.tensor(STAND_REFERENCE, device=device)

    def reset(self, ids: Tensor, com: Tensor) -> None:
        """Reset history only where a new physical trajectory starts."""
        self.active[ids] = False
        self.blend[ids] = 0.0
        self.previous_com[ids] = com[ids]

    def command(
        self,
        delta: Tensor,
        distance: Tensor,
        speed: Tensor,
        *,
        enter: float,
        leave: float,
        update: bool,
        expert: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Blend braking into a fixed forward heading without normalizing zero."""
        ready = ((distance <= enter) & (speed < 0.07)) | (distance <= 0.06)
        if update:
            self.active.copy_((self.active | ready) & (distance <= leave))
            self.blend.copy_(
                torch.where(self.active, (self.blend + 1 / 80).clamp_max(1), 0.0)
            )
        # BC rows are independent and must never borrow a previous row's latch.
        alpha = (
            ready.float()
            if expert
            else torch.where(self.full, self.blend, self.blend * self.strength)
        )
        # Near the center even a single millimeter can flip a unit goal vector.
        heading = delta.clone()
        heading[:, 0].clamp_min_(0.04)
        heading[:, 1] *= 1 - alpha
        changed = (delta[:, 0] < 0.04) | (alpha > 0)
        direction = torch.where(
            changed[:, None],
            torch.nn.functional.normalize(heading, dim=-1),
            delta / distance[:, None].clamp_min(1e-3),
        )
        return direction, alpha, ready if expert else self.active


def support_margin(
    bounds: Tensor, contact: Tensor, com_x: Tensor, velocity_x: Tensor
) -> tuple[Tensor, Tensor]:
    """Measure sagittal clearance using only contacting feet, in meters."""
    rear, front, _ = bounds.unbind(-1)
    low = rear.masked_fill(~contact, torch.inf).amin(1)
    high = front.masked_fill(~contact, -torch.inf).amax(1)

    def margin(x: Tensor) -> Tensor:
        return torch.minimum(high - x, x - low).clamp_min(-0.15)

    # Approximate the capture point at nominal center-of-mass height.
    return margin(com_x), margin(com_x + math.sqrt(0.77 / 9.81) * velocity_x)


def balance_terms(
    *,
    joint: Tensor,
    reference: Tensor,
    torso_quat: Tensor,
    height: Tensor,
    com: Tensor,
    com_velocity: Tensor,
    omega: Tensor,
    bounds: Tensor,
    contact: Tensor,
    distance: Tensor,
    gate: Tensor,
    open_space: Tensor,
    goal_radius: float,
) -> dict[str, Tensor]:
    """Score upright, sustained support independently from proximity to center."""
    w, x, y, z = torso_quat.unbind(1)
    pitch = torch.atan2(2 * (x * z + w * y), 1 - 2 * (x * x + y * y))
    lean = ((pitch.abs() - math.radians(10)) / math.radians(18)).clamp(0, 1)
    upright = torch.exp(-2.5 * lean.square())
    margin, predicted = support_margin(
        bounds, contact, com[:, 0], com_velocity[:, 0]
    )
    safe_margin = torch.minimum(margin, predicted)
    reserve = (safe_margin / 0.055).clamp(0, 1)
    speed = com_velocity.norm(dim=1)
    quiet = torch.exp(-(speed / 0.065).square() - omega.square().sum(1) / 0.12)
    pose = torch.exp(
        -(joint - reference).square().mean(1) / 0.08
        - ((height - 0.744) / 0.07).square()
    )
    both = contact.all(1)
    quality = 0.40 * quiet + 0.25 * pose + 0.20 * reserve + 0.15 * both.float()
    quality *= (0.4 + 0.6 * upright) * (0.45 + 0.55 * reserve)
    inside = distance <= goal_radius
    # Keep a useful gradient for stepping back inside the goal zone.
    quality *= inside
    risk = ((0.04 - safe_margin) / 0.06).clamp(0, 1)
    cost = 0.18 * lean.square() * open_space + gate * (
        0.20 * risk + 0.12 * (speed / 0.2).clamp_max(1) + 0.15 * (~inside)
    )
    balanced = (
        both
        & (pitch.abs() <= math.radians(15))
        & (safe_margin >= 0.03)
        & (speed < 0.06)
    )
    return dict(
        quality=quality,
        cost=cost,
        balanced=balanced,
        torso_pitch=pitch,
        com_speed=speed,
        support_margin=margin,
        capture_margin=predicted,
    )
