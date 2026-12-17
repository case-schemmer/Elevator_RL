from typing import Dict
import numpy as np
import torch

from config import SimConfig


class SMDPReplayBuffer:
    def __init__(self, capacity: int, cfg: SimConfig, batch_size: int = 128):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        k = cfg.num_cars
        n_act = k + 1

        # NumPy backing arrays for fast scalar/row writes in add()
        self.s_global = np.zeros((capacity, cfg.global_dim), dtype=np.float32)
        self.s_call = np.zeros((capacity, cfg.call_dim), dtype=np.float32)
        self.s_cars = np.zeros((capacity, k, cfg.car_dim), dtype=np.float32)
        self.mask = np.zeros((capacity, n_act), dtype=bool)

        self.ns_global = np.zeros((capacity, cfg.global_dim), dtype=np.float32)
        self.ns_call = np.zeros((capacity, cfg.call_dim), dtype=np.float32)
        self.ns_cars = np.zeros((capacity, k, cfg.car_dim), dtype=np.float32)
        self.nmask = np.zeros((capacity, n_act), dtype=bool)

        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dts = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

        # Zero-copy shared-memory PyTorch views
        self._views = (
            torch.from_numpy(self.s_global),
            torch.from_numpy(self.s_call),
            torch.from_numpy(self.s_cars),
            torch.from_numpy(self.mask),
            torch.from_numpy(self.actions),
            torch.from_numpy(self.rewards),
            torch.from_numpy(self.dts),
            torch.from_numpy(self.ns_global),
            torch.from_numpy(self.ns_call),
            torch.from_numpy(self.ns_cars),
            torch.from_numpy(self.nmask),
            torch.from_numpy(self.dones),
        )

        # Pre-allocated CPU batch buffers (zero per-step allocations)
        self._batch_size = batch_size
        self._out = tuple(
            torch.empty((batch_size,) + v.shape[1:], dtype=v.dtype) for v in self._views
        )

    def add(
        self,
        obs: Dict[str, np.ndarray],
        mask: np.ndarray,
        action: int,
        reward: float,
        dt: float,
        next_obs: Dict[str, np.ndarray],
        next_mask: np.ndarray,
        done: bool,
    ) -> None:
        i = self.ptr
        self.s_global[i] = obs["global"]
        self.s_call[i] = obs["call"]
        self.s_cars[i] = obs["cars"]
        self.mask[i] = mask

        self.ns_global[i] = next_obs["global"]
        self.ns_call[i] = next_obs["call"]
        self.ns_cars[i] = next_obs["cars"]
        self.nmask[i] = next_mask

        self.actions[i] = action
        self.rewards[i] = reward
        self.dts[i] = dt
        self.dones[i] = 1.0 if done else 0.0

        self.ptr = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator):
        idx = torch.from_numpy(rng.integers(0, self.size, size=batch_size))
        if device.type == "cpu" and batch_size == self._batch_size:
            for src, dst in zip(self._views, self._out):
                torch.index_select(src, 0, idx, out=dst)
            return self._out
        return tuple(torch.index_select(src, 0, idx).to(device) for src in self._views)