"""Slew-limited variation of CAT's planar speed request during training."""

import torch


class CatTrainingSpeed:
    version = "slew_0p20_v1"
    acceleration_m_s2 = 0.20
    target_scale = (0.55, 1.15)
    hold_seconds = (0.8, 1.6)

    def __init__(self, num_envs, device, *, seed, dt):
        self.max_delta = self.acceleration_m_s2 * dt
        self.hold_min, self.hold_max = (round(t / dt) for t in self.hold_seconds)
        self.generator = torch.Generator(device=device).manual_seed(seed)
        self.speed = torch.zeros(num_envs, device=device)
        self.scale = torch.ones_like(self.speed)
        self.remaining = torch.zeros_like(self.speed, dtype=torch.long)

    def apply(self, command, initial, invalid, *, advance):
        planar = command[:, 1:3]
        nominal = planar.norm(dim=-1)
        moving = (nominal > 1e-6) & (command[:, 0] > 0) & ~invalid
        active = moving & ~initial & advance
        if advance:
            # A separate generator keeps this pilot from consuming native
            # noise, push, and reset draws.
            draw = torch.rand(
                self.scale.shape, generator=self.generator, device=command.device
            )
            low, high = self.target_scale
            scale = low + (high - low) * draw
            hold = torch.randint(
                self.hold_min,
                self.hold_max + 1,
                self.remaining.shape,
                generator=self.generator,
                device=command.device,
            )
            renew = active & (self.remaining == 0)
            self.scale = torch.where(renew, scale, self.scale)
            remaining = torch.where(renew, hold, self.remaining)
            self.remaining = torch.where(active, remaining - 1, 0)
        else:
            self.remaining = torch.where(initial, 0, self.remaining)
        delta = nominal * self.scale - self.speed
        speed = self.speed + delta.clamp(-self.max_delta, self.max_delta)
        # Keep the navigation stop immediate and seed a later restart at zero.
        speed = torch.where(moving, torch.where(initial, nominal, speed), 0.0)
        self.speed = torch.where(initial | advance, speed, self.speed)
        varied = command.clone()
        scale = torch.where(moving, self.speed / nominal.clamp_min(1e-6), 0.0)
        varied[:, 1:3] = planar * scale[:, None]
        return varied
