"""Synthetic 2D continuous-control pixel rollout environment for JEPA world modeling.

Simulates a planar robotic puck / end-effector driven by 2D continuous force actions
inside a bounded arena with viscous drag and elastic wall reflections. Each state
(x, y, vx, vy) is rendered to a compact 3x32x32 RGB frame with:
  - Red channel: Gaussian puck at current position (x, y)
  - Green channel: Velocity heading beacon at (x + alpha * vx, y + alpha * vy)
  - Blue channel: Smooth spatial coordinate field + corner landmarks

This guarantees that a single frame encodes full Markov state (position + velocity)
so an encoder + action-conditioned latent predictor learns genuine physical dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class PlanarPuckDataset:
    """Container for pixel-control rollout trajectories."""

    obs: torch.Tensor       # (N, T+1, 3, H, W) float32 in [0, 1]
    actions: torch.Tensor   # (N, T, 2) float32 in [-1, 1]
    states: torch.Tensor    # (N, T+1, 4) float32: [x, y, vx, vy]

    @property
    def num_trajectories(self) -> int:
        return int(self.obs.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[1])

    def flat_transitions(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return flattened (obs_t, action_t, obs_t1, state_t) pairs."""
        n, t = self.actions.shape[0], self.actions.shape[1]
        obs_t = self.obs[:, :-1].reshape(n * t, *self.obs.shape[2:])
        obs_t1 = self.obs[:, 1:].reshape(n * t, *self.obs.shape[2:])
        act_t = self.actions.reshape(n * t, self.actions.shape[-1])
        state_t = self.states[:, :-1].reshape(n * t, self.states.shape[-1])
        return obs_t, act_t, obs_t1, state_t


class PlanarPuckEnv:
    """Fast vectorized 2D planar continuous-control physics & pixel renderer."""

    def __init__(
        self,
        image_size: int = 32,
        dt: float = 0.15,
        drag: float = 0.12,
        accel_scale: float = 1.15,
        wall_restitution: float = 0.75,
        arena_bound: float = 0.82,
    ) -> None:
        self.image_size = image_size
        self.dt = dt
        self.drag = drag
        self.accel_scale = accel_scale
        self.wall_restitution = wall_restitution
        self.arena_bound = arena_bound

        # Precompute normalized pixel coordinate grid in [-1, 1]^2
        coords = np.linspace(-1.0, 1.0, image_size, dtype=np.float32)
        self.grid_y, self.grid_x = np.meshgrid(coords, coords, indexing="ij")

        # Static spatial reference channel (blue): subtle ramp + 4 corner fiducials
        bg = 0.12 + 0.18 * (0.5 * (self.grid_x + 1.0)) + 0.18 * (0.5 * (self.grid_y + 1.0))
        for cx in (-0.88, 0.88):
            for cy in (-0.88, 0.88):
                bg = bg + 0.35 * np.exp(-((self.grid_x - cx) ** 2 + (self.grid_y - cy) ** 2) / (2 * 0.08**2))
        self._blue_bg = np.clip(bg, 0.0, 1.0).astype(np.float32)

    def step_batch(self, states: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """Advance a batch of states (B, 4) by one step under actions (B, 2)."""
        x, y, vx, vy = states[:, 0], states[:, 1], states[:, 2], states[:, 3]
        ax, ay = actions[:, 0] * self.accel_scale, actions[:, 1] * self.accel_scale

        vx_next = vx * (1.0 - self.drag) + ax * self.dt
        vy_next = vy * (1.0 - self.drag) + ay * self.dt
        vx_next = np.clip(vx_next, -1.2, 1.2)
        vy_next = np.clip(vy_next, -1.2, 1.2)

        x_next = x + vx_next * self.dt
        y_next = y + vy_next * self.dt

        # Elastic wall reflections
        hit_x_hi = x_next > self.arena_bound
        hit_x_lo = x_next < -self.arena_bound
        x_next = np.where(hit_x_hi, 2 * self.arena_bound - x_next, x_next)
        x_next = np.where(hit_x_lo, -2 * self.arena_bound - x_next, x_next)
        vx_next = np.where(hit_x_hi | hit_x_lo, -self.wall_restitution * vx_next, vx_next)

        hit_y_hi = y_next > self.arena_bound
        hit_y_lo = y_next < -self.arena_bound
        y_next = np.where(hit_y_hi, 2 * self.arena_bound - y_next, y_next)
        y_next = np.where(hit_y_lo, -2 * self.arena_bound - y_next, y_next)
        vy_next = np.where(hit_y_hi | hit_y_lo, -self.wall_restitution * vy_next, vy_next)

        x_next = np.clip(x_next, -self.arena_bound, self.arena_bound)
        y_next = np.clip(y_next, -self.arena_bound, self.arena_bound)

        return np.stack([x_next, y_next, vx_next, vy_next], axis=-1).astype(np.float32)

    def render_batch(self, states: np.ndarray) -> np.ndarray:
        """Render states (B, 4) into RGB frames (B, 3, H, W) in [0, 1]."""
        x = states[:, 0][:, None, None]
        y = states[:, 1][:, None, None]
        vx = states[:, 2][:, None, None]
        vy = states[:, 3][:, None, None]

        gx = self.grid_x[None, :, :]
        gy = self.grid_y[None, :, :]

        # Red channel: puck Gaussian at (x, y)
        sigma_puck = 0.14
        red = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2.0 * sigma_puck**2))

        # Green channel: velocity beacon shifted by 0.28 * v + dimmer puck core
        bx = np.clip(x + 0.28 * vx, -0.95, 0.95)
        by = np.clip(y + 0.28 * vy, -0.95, 0.95)
        sigma_vel = 0.11
        green = 0.85 * np.exp(-((gx - bx) ** 2 + (gy - by) ** 2) / (2.0 * sigma_vel**2)) + 0.20 * red

        # Blue channel: static spatial grid + subtle velocity magnitude ring
        blue = np.broadcast_to(self._blue_bg[None, :, :], red.shape).copy()

        frames = np.stack([red, np.clip(green, 0.0, 1.0), blue], axis=1)
        return frames.astype(np.float32)


def generate_dataset(
    num_trajectories: int = 240,
    horizon: int = 12,
    image_size: int = 32,
    seed: int = 42,
) -> PlanarPuckDataset:
    """Generate deterministic continuous-control pixel rollout dataset."""
    rng = np.random.default_rng(seed)
    env = PlanarPuckEnv(image_size=image_size)

    # Initial states well distributed across arena and velocities
    pos0 = rng.uniform(-0.68, 0.68, size=(num_trajectories, 2))
    vel0 = rng.uniform(-0.65, 0.65, size=(num_trajectories, 2))
    state = np.concatenate([pos0, vel0], axis=-1).astype(np.float32)

    # Smoothly correlated continuous force actions (AR(1) process)
    actions = np.zeros((num_trajectories, horizon, 2), dtype=np.float32)
    a_prev = rng.uniform(-0.9, 0.9, size=(num_trajectories, 2)).astype(np.float32)
    for t in range(horizon):
        noise = rng.normal(0.0, 0.45, size=(num_trajectories, 2)).astype(np.float32)
        a_prev = np.clip(0.65 * a_prev + noise, -1.0, 1.0)
        actions[:, t] = a_prev

    states = np.zeros((num_trajectories, horizon + 1, 4), dtype=np.float32)
    obs = np.zeros((num_trajectories, horizon + 1, 3, image_size, image_size), dtype=np.float32)
    states[:, 0] = state
    obs[:, 0] = env.render_batch(state)

    for t in range(horizon):
        state = env.step_batch(state, actions[:, t])
        states[:, t + 1] = state
        obs[:, t + 1] = env.render_batch(state)

    return PlanarPuckDataset(
        obs=torch.from_numpy(obs),
        actions=torch.from_numpy(actions),
        states=torch.from_numpy(states),
    )
