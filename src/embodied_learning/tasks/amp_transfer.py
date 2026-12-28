"""Optional smooth passage terms for grouped G1 rollouts at 50 Hz."""

import math

import torch
from torch import Tensor
from torch.nn import functional as F


def _ramp(x: Tensor) -> Tensor:
    t = x.clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def hurdle_posture_cost(quat: Tensor, omega: Tensor) -> Tensor:
    """Bound excess torso pitch, roll and root angular speed in task units."""
    w, x, y, z = quat.unbind(-1)
    pitch = torch.asin((2 * (w * y - x * z)).clamp(-1.0, 1.0)).abs()
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x.square() + y.square())).abs()
    speed = omega[:, :2].norm(dim=1)
    cost = (
        0.15 * (pitch / math.radians(15) - 1).clamp_min(0).square()
        + 0.07 * ((roll - math.radians(8)) / math.radians(10)).clamp_min(0).square()
        + 0.04 * ((speed - 0.8) / 1.5).clamp_min(0).square()
    )
    return 0.25 * torch.tanh(cost / 0.25)


def shape_transfer_terms(
    terms: dict[str, Tensor],
    sdf: Tensor,
    front: Tensor,
    rear: Tensor,
    low_x: Tensor,
    high_x: Tensor,
    hurdles: Tensor,
    supported: Tensor,
) -> Tensor:
    """Ease into transfer and narrow clearance for the passing foot only."""
    # Keep the approach for shifting weight wider than the lift-credit window.
    enter = front.amax(1, keepdim=True) - low_x
    leave = high_x - rear.amin(1, keepdim=True)
    weight = (
        _ramp((enter + 0.40) / 0.18) * _ramp((leave + 0.12) / 0.12) * hurdles
    ).amax(1)
    terms["field_vel_track"] *= 1 - 0.15 * weight
    terms["heading_align"] *= 1 - 0.10 * weight

    # Apply relief before max reduction. Restore the full cost for near-zero
    # clearance, penetration, lost support or unsafe contact.
    entering = _ramp((front[:, None] - low_x[..., None] + 0.20) / 0.10)
    leaving = _ramp((high_x[..., None] - rear[:, None] + 0.12) / 0.12)
    feet = sdf[:, 3:5]
    relief = (entering * leaving * hurdles[..., None]).amax(1)
    relief *= supported[:, None] * _ramp((feet - 0.005) / 0.020)
    foot_cost = F.softplus((0.050 - 0.025 * relief - feet) / 0.020)
    foot_cost = (foot_cost * (1 - 0.60 * relief)).amax(1)
    # The field reward uses head, feet, hands, knees and shoulders, in that order.
    other = torch.minimum(sdf[:, 0], sdf[:, 5:].amin(1))
    barrier = torch.maximum(foot_cost, F.softplus((0.050 - other) / 0.020))
    terms["sdf_barrier"] = torch.where(
        hurdles.any(1), barrier.clamp_max(5.0), terms["sdf_barrier"]
    )
    return weight


class TransferHistory:
    """Track per-obstacle preparation and height records and per-foot stance."""

    def __init__(self, n: int, boxes: int, device: torch.device) -> None:
        self.prep = torch.zeros((n, boxes), dtype=torch.long, device=device)
        self.age = torch.zeros((n, 2), dtype=torch.long, device=device)
        self.prev_sole = torch.zeros((n, 2), device=device)
        self.previous = torch.zeros((n, boxes, 2), dtype=torch.bool, device=device)
        self.seen = torch.zeros_like(self.previous)

    def reset(self, ids: Tensor) -> None:
        """Clear all state for restarted slots only."""
        self.prep[ids] = 0
        self.age[ids] = 0
        self.prev_sole[ids] = 0
        self.previous[ids] = False
        self.seen[ids] = False

    def seed(self, ids: Tensor, inside: Tensor) -> None:
        """A demonstration may start with one foot already inside the lift zone."""
        self.previous[ids] = inside
        self.seen[ids] = inside

    def lift_delta(self, record: Tensor, height: Tensor, eligible: Tensor) -> Tensor:
        """Pay new in-window height only, even if the foot leaves and re-enters."""
        # Reference resets outside this window can start in a prior walking swing.
        record *= self.seen
        increase = (height - record).clamp_min(0.0) * eligible
        record += increase
        credit = increase * self.previous
        self.previous.copy_(eligible)
        self.seen |= eligible
        return credit

    def prepare(
        self,
        before: Tensor,
        double_support: Tensor,
        velocity: Tensor,
        progress: Tensor,
    ) -> Tensor:
        """Allow 20 double-stance weight-transfer steps per bar."""
        shifting = (velocity[:, 1].abs() > 0.03) | (progress > 0.05)
        active = before & (double_support & shifting)[:, None] & (self.prep < 20)
        self.prep += active.long()
        return active.any(1)

    def gait_costs(
        self,
        contact: Tensor,
        speed: Tensor,
        sole: Tensor,
        walking: Tensor,
        flat: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Use material-point speed in m/s, rejecting impact and toe-off frames."""
        # Positive age counts consecutive contact. Negative age counts flight.
        self.age = torch.where(
            contact, self.age.clamp_min(0) + 1, self.age.clamp_max(0) - 1
        )
        rapid = ((speed - 0.20) / 0.50).clamp(0.0, 1.0).square()
        slip = 0.05 * (rapid * (self.age >= 2)).amax(1) * walking
        # Only penalize a fast, low, nearly level mid-swing in open space.
        level = (sole - self.prev_sole).abs() < 0.004
        mid = (self.age <= -3) & (self.age >= -18) & level
        low = ((0.025 - sole) / 0.025).clamp(0.0, 1.0)
        drag = 0.025 * (rapid * mid * low).amax(1) * flat
        self.prev_sole.copy_(sole)
        return slip, drag
