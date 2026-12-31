"""Support-aware hurdle and roof rewards for guided G1 training."""

from __future__ import annotations

import torch
from torch import Tensor

from embodied_learning.tasks.amp_progress import ProgressReward
from embodied_learning.tasks.amp_transfer import (
    TransferHistory,
    hurdle_posture_cost,
    shape_transfer_terms,
)


class GuidedProgress(ProgressReward):
    """Keep passage history, including progress preceding a reference reset."""

    def __init__(self, n: int, boxes: int, device: torch.device) -> None:
        super().__init__(n, boxes, device)
        self.lift = torch.zeros_like(self.swing, dtype=torch.float32)
        self.landed = torch.zeros_like(self.swing)
        self.swing_steps = torch.zeros_like(self.swing, dtype=torch.long)
        self.hold = torch.zeros_like(self.lead, dtype=torch.long)
        self.foot_best = torch.full_like(self.best, -torch.inf)
        self.transfer_history = TransferHistory(n, boxes, device)
        self.swing_air = torch.zeros((n, 2), device=device, dtype=torch.float32)
        self.swing_zmax = torch.zeros((n, 2), device=device, dtype=torch.float32)
        self.prev_contact = torch.ones((n, 2), device=device, dtype=torch.bool)
        self.last_step_foot = torch.full((n,), -1, device=device, dtype=torch.long)
        self.foot_dx_ema = torch.zeros((n,), device=device, dtype=torch.float32)

    def reset(self, ids: Tensor, distance: Tensor) -> None:
        super().reset(ids, distance)
        self.lift[ids] = 0
        self.landed[ids] = False
        self.swing_steps[ids] = 0
        self.hold[ids] = 0
        self.foot_best[ids] = -torch.inf
        self.transfer_history.reset(ids)
        self.swing_air[ids] = 0.0
        self.swing_zmax[ids] = 0.0
        self.prev_contact[ids] = True
        self.last_step_foot[ids] = -1
        self.foot_dx_ema[ids] = 0.0

    def seed(
        self,
        ids: Tensor,
        boxes: Tensor,
        bounds: Tensor,
        head_rear: Tensor,
        entered: Tensor,
        cleared: Tensor,
    ) -> None:
        """Suppress repeated entry, swing and clearance rewards on late starts."""
        low, high = boxes[..., :3] - boxes[..., 3:], boxes[..., :3] + boxes[..., 3:]
        valid = boxes[..., 3] > 0
        roof = valid & (low[..., 2] > 0.6)
        bar = valid & ~roof
        rear, front, sole = bounds.unbind(-1)
        beyond = rear[:, None, :] > high[..., 0:1]
        past = bar[..., None] & beyond
        past_entry = roof & (head_rear[:, None] >= low[..., 0])
        entered[ids] = past_entry if entered.ndim == 2 else past_entry.any(1)
        cleared[ids] = past.all(2) | (roof & (head_rear[:, None] > high[..., 0]))
        self.lead[ids] = past.any(2)
        self.landed[ids] = past & (sole[:, None, :] < 0.02)
        self.swing[ids] = bar[..., None] & (front[:, None, :] >= low[..., 0:1])
        self.lift[ids] = torch.where(
            self.swing[ids],
            1.0,
            (sole[:, None, :] / (high[..., 2:3] + 0.06)).clamp(0, 1),
        )
        self.foot_best[ids] = front.amax(1)
        self.transfer_history.seed(
            ids, bar[..., None] & (front[:, None, :] >= low[..., 0:1] - 0.20)
        )

    def guided(
        self,
        boxes: Tensor,
        aux: dict[str, Tensor],
        events: dict[str, Tensor],
        cleared: Tensor,
        waist: Tensor,
        gravity: Tensor,
        velocity: Tensor,
        contact: Tensor,
        terms: dict[str, Tensor],
        drive: Tensor,
        gate: Tensor,
        stalled: Tensor,
        *,
        torso_quat: Tensor | None = None,
        root_ang_vel_b: Tensor | None = None,
        foot_speed: Tensor | None = None,
        foot_dx: Tensor | None = None,
        narrow_hurdle: bool = False,
        anti_drag: bool = False,
        allow_bypass: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        """Shape controlled transfer and require sustained supported recovery."""
        if narrow_hurdle and torso_quat is not None:
            raise ValueError("Cannot combine narrow_hurdle with shaped transfer.")
        if anti_drag and torso_quat is not None:
            raise ValueError("Cannot combine anti_drag with shaped transfer.")
        low, high = boxes[..., :3] - boxes[..., 3:], boxes[..., :3] + boxes[..., 3:]
        valid = boxes[..., 3] > 0
        roof = valid & (low[..., 2] > 0.6)
        bar = valid & ~roof
        if allow_bypass is not None:
            # On gapped, narrow or tilted bypassable scenes, let the 3D field
            # choose crossing vs detour instead of forcing hurdle lift bonuses.
            bar = bar & (~allow_bypass[:, None])
        safe = events["safe_progress"]
        rear, front, sole = aux["foot_bounds"].unbind(-1)
        x = aux["root_xy"][:, 0]
        foremost = front.amax(1)
        foot_gain = torch.where(
            torch.isfinite(self.foot_best),
            (foremost - self.foot_best).clamp(0, 0.024),
            0.0,
        )
        self.foot_best = torch.maximum(self.foot_best, foremost)
        # Pelvis ahead of both toes or an extended, pitching root signals a dive.
        over = (x - foremost).clamp_min(0.0)
        tilt = gravity[:, 0].abs()
        supported = (
            contact.any(1)
            & (over < 0.03)
            & (tilt < 0.45)
            & (velocity[:, 2] > -0.45)
            & safe
        )
        near_lead = 0.24 if narrow_hurdle else 0.36
        near = (
            bar
            & (foremost[:, None] >= low[..., 0] - near_lead)
            & (rear.amin(1)[:, None] <= high[..., 0] + 0.12)
        )
        transfer = near.any(1)
        passage = (
            roof
            & (x[:, None] >= low[..., 0] - 0.75)
            & (x[:, None] <= high[..., 0] + 0.65)
        ).any(1)
        # Avoid rewarding a stationary double stance. Relax the pace constraint
        # only during a supported transfer, not merely near the obstacle.
        rising = (sole.amax(1) > 0.018) & (contact.sum(1) == 1)
        signals: dict[str, Tensor] = {}
        shaped = torso_quat is not None
        if torso_quat is not None:
            if root_ang_vel_b is None or foot_speed is None:
                raise ValueError(
                    "Shaped transfer requires both angular and foot speeds."
                )
            ctx = events["amp_context"]
            free = (ctx != 1) & ~events["under_roof"] & ~passage
            hurdle = (ctx == 2) & free
            flat = (ctx == 0) & free
            eligible_bars = bar & hurdle[:, None]
            weight = shape_transfer_terms(
                terms,
                aux["sdf"],
                front,
                rear,
                low[..., 0],
                high[..., 0],
                eligible_bars,
                supported,
            )
            # Sharing support with the roof recovery logic is intentional.
            # Torso lean incurs a bounded cost without invalidating a landing.
            posture = hurdle_posture_cost(torso_quat, root_ang_vel_b) * hurdle
            slip, drag = self.transfer_history.gait_costs(
                contact, foot_speed, sole, flat | hurdle, flat
            )
            transfer = weight > 0
            loaded = supported & ~stalled
            moving = transfer & loaded & rising
            preparing = self.transfer_history.prepare(
                eligible_bars
                & ~self.lead
                & (foremost[:, None] >= low[..., 0] - 0.40),
                loaded & contact.all(1),
                velocity,
                self.progress_ratio,
            )
            gate = torch.where(moving | preparing, torch.ones_like(gate), gate)
            # Match the drive cap inside and outside the transfer. Restore the
            # original roof shaping below. Only new records receive extra credit.
            fraction = self.progress_ratio.clamp_max(1.0)
            drive = torch.where(free, 0.35 * fraction - 0.12 * stalled, drive)
            moving_bonus = 0.10 * weight * fraction * moving
            moving_bonus -= posture + slip + drag
            signals.update(
                hurdle_posture_cost=posture,
                foot_slip_cost=slip,
                foot_drag_cost=drag,
                preparation_gate=preparing,
            )
        else:
            if root_ang_vel_b is not None or (
                foot_speed is not None and not anti_drag
            ):
                raise ValueError("Shaped transfer requires a torso quaternion.")
            if narrow_hurdle:
                # Budget single-support swing bonus per foot per bar (~0.56 s at
                # 50 Hz) to stop slow hovering while preserving trail-foot steps.
                active_swing = (
                    near[..., None]
                    & (~contact[:, None, :])
                    & (sole[:, None, :] > 0.018)
                    & (~self.landed)
                    & ((contact.sum(1) == 1) & supported & ~stalled)[:, None, None]
                )
                moving = (active_swing & (self.swing_steps < 28)).any(dim=(1, 2))
                self.swing_steps += active_swing.long()
            else:
                moving = transfer & supported & rising & ~stalled
            terms["field_vel_track"] *= torch.where(transfer, 0.3, 1.0)
            terms["heading_align"] *= torch.where(transfer, 0.45, 1.0)
            terms["sdf_barrier"] *= torch.where(transfer & supported, 0.4, 1.0)
            gate = torch.where(moving, torch.ones_like(gate), gate)
            drive = torch.where(transfer, drive.clamp_max(0.10), drive)
            moving_bonus = 0.30 * moving
            if anti_drag:
                if foot_speed is None:
                    raise ValueError("Anti-drag penalties require foot_speed.")
                crouched = events["under_roof"] | passage
                h_target = torch.where(crouched, 0.05, 0.06)[:, None]
                moving_foot = ((foot_speed - 0.15) / 0.60).clamp(0.0, 1.0)
                low_gap = ((h_target - sole) / h_target).clamp(0.0, 1.0).square()
                mw = aux.get("move_weight")
                move_active = (
                    mw.clamp(0.0, 1.0) if mw is not None else torch.ones_like(x)
                )
                drag = 0.35 * (moving_foot * low_gap).sum(dim=1) * move_active
                slip_rate = ((foot_speed - 0.10) / 0.50).clamp(0.0, 1.0).square()
                slip = 0.35 * (contact.to(dtype=foot_speed.dtype) * slip_rate).sum(
                    dim=1
                )
                dx_signed = (
                    foot_dx
                    if foot_dx is not None
                    else 0.5
                    * ((front[:, 0] + rear[:, 0]) - (front[:, 1] + rear[:, 1]))
                )
                walk_free = (
                    (move_active > 0.5)
                    & (aux["goal_dist"] > 0.45)
                    & (~transfer)
                    & safe
                )
                alpha = 0.02 / 1.5
                self.foot_dx_ema = torch.where(
                    walk_free,
                    (1.0 - alpha) * self.foot_dx_ema + alpha * dx_signed,
                    0.90 * self.foot_dx_ema,
                )
                limp = (
                    0.40
                    * ((self.foot_dx_ema.abs() - 0.042) / 0.055).clamp(0.0, 1.0)
                    * walk_free.to(dtype=foot_speed.dtype)
                )
                touchdown = contact & (~self.prev_contact)
                air_td = self.swing_air
                zmax_td = self.swing_zmax
                land_dx = torch.stack((dx_signed, -dx_signed), dim=1)
                target_dx = (0.48 * aux["target_speed"]).clamp(0.14, 0.26)[:, None]
                air_q = ((air_td - 0.08) / 0.18).clamp(0.0, 1.0) * (
                    (0.60 - air_td) / 0.15
                ).clamp(0.0, 1.0)
                z_q = ((zmax_td - 0.012) / (h_target - 0.012)).clamp(0.0, 1.0)
                dx_q = (land_dx / target_dx).clamp(0.0, 1.0)
                foot_idx = torch.tensor((0, 1), device=x.device, dtype=torch.long)[
                    None, :
                ]
                alt_ok = (self.last_step_foot[:, None] == -1) | (
                    self.last_step_foot[:, None] != foot_idx
                )
                guidance = aux.get("guidance")
                if guidance is not None:
                    dir_xy = guidance[:, 1, :2]
                    unit_dir = dir_xy / dir_xy.norm(dim=-1, keepdim=True).clamp_min(
                        1e-6
                    )
                    fwd_speed = (velocity[:, :2] * unit_dir).sum(dim=-1)
                else:
                    heading = aux.get("heading_xy")
                    fwd_speed = (
                        (velocity[:, :2] * heading).sum(dim=-1)
                        if heading is not None
                        else velocity[:, 0]
                    )
                fwd_gate = (fwd_speed / 0.20).clamp(0.0, 1.0)[:, None]
                valid_td = (
                    touchdown & alt_ok & walk_free[:, None] & (~stalled[:, None])
                )
                step_q = (
                    air_q
                    * z_q
                    * dx_q
                    * valid_td.to(dtype=foot_speed.dtype)
                    * fwd_gate
                )
                alt_step = 2.50 * step_q.sum(dim=1)
                stepped = valid_td & (land_dx >= 0.02) & (air_td >= 0.08)
                step_l, step_r = stepped[:, 0], stepped[:, 1]
                new_last = self.last_step_foot
                new_last = torch.where(step_l & ~step_r, 0, new_last)
                new_last = torch.where(step_r & ~step_l, 1, new_last)
                new_last = torch.where(~walk_free, -1, new_last)
                self.last_step_foot = new_last
                single_sup = contact.sum(dim=1, keepdim=True) == 1
                in_air = ~contact
                self.swing_air = torch.where(
                    in_air,
                    self.swing_air + torch.where(single_sup, 0.02, 0.0),
                    torch.zeros_like(self.swing_air),
                )
                self.swing_zmax = torch.where(
                    in_air,
                    torch.maximum(self.swing_zmax, sole),
                    torch.zeros_like(self.swing_zmax),
                )
                self.prev_contact = contact.clone()
                moving_bonus = moving_bonus + alt_step - (drag + slip + limp)
                signals.update(
                    foot_drag_cost=drag,
                    foot_slip_cost=slip,
                    gait_limp_cost=limp,
                    alt_step_bonus=alt_step,
                )
        drive = torch.where(passage, drive.clamp_max(0.20), drive)
        # Credit new lift before overlap, then clearance and a loaded landing.
        lift_distance = 0.20 if (shaped or narrow_hurdle) else 0.34
        approach = (
            near[..., None]
            & (front[:, None, :] >= low[..., 0:1] - lift_distance)
            & (rear[:, None, :] <= high[..., 0:1])
            & supported[:, None, None]
        )
        height = (sole[:, None, :] / (high[..., 2:3] + 0.06)).clamp(0, 1)
        if shaped or narrow_hurdle:
            delta = self.transfer_history.lift_delta(self.lift, height, approach)
        else:
            delta = (height - self.lift).clamp_min(0.0) * approach
            self.lift += delta
        swing = (
            approach
            & (front[:, None, :] >= low[..., 0:1])
            & (sole[:, None, :] > high[..., 2:3] + 0.01)
        )
        past = (
            bar[..., None]
            & (rear[:, None, :] > high[..., 0:1])
            & safe[:, None, None]
        )
        lead = past.any(2)
        landing = past & contact[:, None, :] & supported[:, None, None]
        swung = (swing & ~self.swing).sum((1, 2))
        led = (lead & ~self.lead).sum(1)
        landed = (landing & ~self.landed).sum((1, 2))
        self.swing |= swing
        self.lead |= lead
        self.landed |= landing
        # The head alone can cross the exit while both feet are still inside.
        stable = (
            supported
            & (aux["pelvis_z"] >= 0.72)
            & (waist.abs() <= 0.25)
            & (tilt < 0.22)
            & (velocity[:, 2].abs() < 0.25)
            & (velocity[:, :2].norm(dim=-1) < 0.85)
        )
        planted = (contact[:, None, :] & (rear[:, None, :] > high[..., 0:1])).any(2)
        ready = (
            roof & cleared & (x[:, None] > high[..., 0]) & planted & stable[:, None]
        )
        # Boxes are sorted along the route. Do not pay for a missed recovery
        # under the next obstacle or batch two roof exits into one later stand.
        ready[:, :-1] &= ~valid[:, 1:] | (
            (x[:, None] < low[:, 1:, 0]) & ~cleared[:, 1:]
        )
        self.hold = torch.where(ready, self.hold + 1, 0)
        recovered = (self.hold >= 15) & ~self.recovered
        self.recovered |= recovered
        # Reduce the old head-exit bonus (1.5). The torso-progress
        # term is replaced by the advance of the foremost foot.
        clearance = events["cleared_count"]
        head_pass = events.get("cleared_roof_count")
        if head_pass is None:
            # Older event records only cover homogeneous scenes.
            head_pass = clearance * (roof & cleared).any(1)
        effort = (
            2.0 * delta.sum((1, 2))
            + 0.8 * swung
            + 0.8 * led
            + 1.2 * landed
            + 1.5 * (clearance - head_pass)
            - 1.25 * head_pass
            + 5.0 * recovered.sum(1)
        )
        effort += moving_bonus + 0.32 * (foot_gain / 0.024) * passage * supported
        unstable = (over / 0.10).clamp_max(1.0) + ((tilt - 0.42) / 0.25).clamp(
            0.0, 1.0
        )
        effort -= 0.65 * unstable
        # Braking matters even when the torso has already entered the goal.
        braking = (1 - aux["goal_dist"] / 0.45).clamp(0, 1)
        effort -= (
            0.6
            * braking
            * (velocity[:, :2].norm(dim=-1) - aux["target_speed"]).clamp(0, 1)
        )
        return (
            drive + effort,
            gate,
            dict(
                swing_clearance=swung,
                lead_foot_clear=led,
                foot_landing=landed,
                roof_recovery=recovered.sum(1),
                stalled=stalled,
                **signals,
            ),
        )
