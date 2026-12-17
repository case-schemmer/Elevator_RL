import argparse
import csv
import os
import time
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn.functional as F

from config import SimConfig, TrainConfig
from models import build_q_network
from simulator import ElevatorSMDP


def get_device(requested: str = "cpu") -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_temporal_group(t_sec: float) -> int:
    """
    Partition workday into 3 traffic regimes (t=0 is 9:00 AM, t=28800 is 5:00 PM):
      0: Morning Up-Peak   (t < 10:00 AM, covers 9:00 AM + 3*sigma)
      1: Midday Inter-Floor (10:00 AM <= t < 4:00 PM)
      2: Evening Down-Peak  (t >= 4:00 PM, covers 5:00 PM - 3*sigma onward)
    """
    if t_sec < 3600.0:
        return 0
    if t_sec < 25200.0:
        return 1
    return 2


class GroupBuffer:
    """Zero-allocation CPU ring buffer for a single temporal regime."""

    def __init__(self, capacity: int, cfg: SimConfig, batch_size: int):
        self.capacity = capacity
        self.ptr = 0
        self.size = 0
        k = cfg.num_cars
        n_act = k + 1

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

    def sample(self, device: torch.device, rng: np.random.Generator):
        idx = torch.from_numpy(rng.integers(0, self.size, size=self._batch_size))
        if device.type == "cpu":
            for src, dst in zip(self._views, self._out):
                torch.index_select(src, 0, idx, out=dst)
            return self._out
        return tuple(torch.index_select(src, 0, idx).to(device) for src in self._views)


class TemporalGroupedReplayBuffer:
    def __init__(self, total_capacity: int, cfg: SimConfig, total_batch_size: int = 128, num_groups: int = 3):
        self.num_groups = num_groups
        per_group_cap = max(1, total_capacity // num_groups)
        base_bs = total_batch_size // num_groups
        rem = total_batch_size % num_groups
        self.group_batch_sizes = [base_bs + (1 if g < rem else 0) for g in range(num_groups)]
        self.groups = [
            GroupBuffer(per_group_cap, cfg, self.group_batch_sizes[g])
            for g in range(num_groups)
        ]

    @property
    def total_size(self) -> int:
        return sum(g.size for g in self.groups)

    def add(self, t_state: float, obs, mask, action, reward, dt, next_obs, next_mask, done) -> None:
        gid = get_temporal_group(t_state)
        self.groups[gid].add(obs, mask, action, reward, dt, next_obs, next_mask, done)

    def active_group_ids(self) -> List[int]:
        return [g for g in range(self.num_groups) if self.groups[g].size >= self.group_batch_sizes[g]]


@torch.inference_mode()
def select_action(
    net: torch.nn.Module,
    obs: Dict[str, np.ndarray],
    mask: np.ndarray,
    eps: float,
    explore_done_prob: float,
    device: torch.device,
    rng: np.random.Generator,
) -> int:
    done_idx = len(mask) - 1
    if eps > 0.0 and rng.random() < eps:
        valid = np.flatnonzero(mask)
        if mask[done_idx] and len(valid) > 1:
            if rng.random() < explore_done_prob:
                return done_idx
            car_choices = valid[valid != done_idx]
            return int(rng.choice(car_choices))
        return int(rng.choice(valid))

    sg = torch.from_numpy(obs["global"]).unsqueeze(0)
    sc = torch.from_numpy(obs["call"]).unsqueeze(0)
    sk = torch.from_numpy(obs["cars"]).unsqueeze(0)
    mk = torch.from_numpy(mask).unsqueeze(0)
    if device.type != "cpu":
        sg, sc, sk, mk = sg.to(device), sc.to(device), sk.to(device), mk.to(device)
    q = net(sg, sc, sk, mk)
    return int(q.argmax(dim=-1).item())


@torch.inference_mode()
def evaluate_policy(
    net: torch.nn.Module,
    eval_seeds,
    device: torch.device,
    eval_env: ElevatorSMDP,
) -> Dict[str, float]:
    net.eval()
    rng = np.random.default_rng(0)
    all_metrics = []
    for seed in eval_seeds:
        obs, mask = eval_env.reset(day_seed=seed)
        done = False
        while not done:
            action = select_action(net, obs, mask, 0.0, 1.0, device, rng)
            obs, mask, _, _, done, info = eval_env.step(action)
        all_metrics.append(info)
    net.train()

    keys = ["awt", "aswt", "p95_wait", "ajt", "full_car_skips", "multi_car_dispatches"]
    return {k: float(np.mean([m[k] for m in all_metrics])) for k in keys}


def pcgrad_update(
    online_net: torch.nn.Module,
    target_net: torch.nn.Module,
    online_params: List[torch.nn.Parameter],
    target_params: List[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    buffer: TemporalGroupedReplayBuffer,
    sim_cfg: SimConfig,
    tr_cfg: TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """One D3QN update across temporal groups with batched targets + vectorized PCGrad."""
    active_ids = buffer.active_group_ids()
    batches = [buffer.groups[gid].sample(device, rng) for gid in active_ids]
    sizes = [b[4].shape[0] for b in batches]
    n_g = len(batches)

    # Batch all groups' Double-DQN target passes into 2 forward calls instead of 2 * n_g
    if n_g == 1:
        b0 = batches[0]
        with torch.no_grad():
            next_act = online_net(b0[7], b0[8], b0[9], b0[10]).argmax(dim=-1, keepdim=True)
            next_q = target_net(b0[7], b0[8], b0[9], b0[10]).gather(1, next_act).squeeze(1)
            split_targets = (b0[5] + (1.0 - b0[11]) * torch.exp(-sim_cfg.beta * b0[6]) * next_q,)
    else:
        all_nsg = torch.cat([b[7] for b in batches], dim=0)
        all_nsc = torch.cat([b[8] for b in batches], dim=0)
        all_nsk = torch.cat([b[9] for b in batches], dim=0)
        all_nmk = torch.cat([b[10] for b in batches], dim=0)
        all_rew = torch.cat([b[5] for b in batches], dim=0)
        all_dts = torch.cat([b[6] for b in batches], dim=0)
        all_dns = torch.cat([b[11] for b in batches], dim=0)

        with torch.no_grad():
            next_act = online_net(all_nsg, all_nsc, all_nsk, all_nmk).argmax(dim=-1, keepdim=True)
            next_q = target_net(all_nsg, all_nsc, all_nsk, all_nmk).gather(1, next_act).squeeze(1)
            all_targets = all_rew + (1.0 - all_dns) * torch.exp(-sim_cfg.beta * all_dts) * next_q
        split_targets = torch.split(all_targets, sizes)

    group_grads: List[torch.Tensor] = []
    loss_sum = 0.0

    for (sg, sc, sk, mk, act, *_), targets in zip(batches, split_targets):
        q_pred = online_net(sg, sc, sk, mk).gather(1, act.unsqueeze(1)).squeeze(1)
        loss = F.smooth_l1_loss(q_pred, targets)
        loss_sum += float(loss.item())

        grads = torch.autograd.grad(loss, online_params, allow_unused=True)
        flat_g = torch.cat([
            g.reshape(-1) if g is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype)
            for g, p in zip(grads, online_params)
        ])
        group_grads.append(flat_g)

    conflicts = 0
    total_pairs = 0

    if n_g == 1:
        g_final = group_grads[0]
    else:
        norms_sq = [torch.dot(g, g) + 1e-8 for g in group_grads]
        pc_grads: List[torch.Tensor] = []

        for i in range(n_g):
            gi = group_grads[i].clone()
            others = [j for j in range(n_g) if j != i]
            rng.shuffle(others)
            for j in others:
                total_pairs += 1
                dot = torch.dot(gi, group_grads[j])
                if dot.item() < 0.0:
                    conflicts += 1
                    gi.add_(group_grads[j], alpha=-(dot / norms_sq[j]).item())
            pc_grads.append(gi)

        g_final = torch.stack(pc_grads, dim=0).mean(dim=0)

    optimizer.zero_grad(set_to_none=True)
    offset = 0
    for p in online_params:
        n = p.numel()
        p.grad = g_final[offset : offset + n].view_as(p)
        offset += n

    torch.nn.utils.clip_grad_norm_(online_params, tr_cfg.grad_clip)
    optimizer.step()

    with torch.no_grad():
        torch._foreach_lerp_(target_params, online_params, tr_cfg.tau_polyak)

    conflict_rate = (conflicts / total_pairs) if total_pairs > 0 else 0.0
    return loss_sum / n_g, conflict_rate


def train(sim_cfg: SimConfig, tr_cfg: TrainConfig, device_str: str = "cpu") -> None:
    os.makedirs(tr_cfg.save_dir, exist_ok=True)
    device = get_device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    print(
        f"Training Wan2024 (D3QN + 3-Group PCGrad | arch={tr_cfg.arch}) on {device} | "
        f"train_freq={tr_cfg.train_freq} | eval_every={tr_cfg.eval_every}",
        flush=True,
    )

    torch.manual_seed(tr_cfg.seed)
    np.random.seed(tr_cfg.seed)
    rng = np.random.default_rng(tr_cfg.seed)

    env = ElevatorSMDP(sim_cfg)
    eval_env = ElevatorSMDP(sim_cfg)
    online_net = build_q_network(sim_cfg, tr_cfg.arch, tr_cfg.hidden_dim).to(device)
    target_net = build_q_network(sim_cfg, tr_cfg.arch, tr_cfg.hidden_dim).to(device)
    target_net.load_state_dict(online_net.state_dict())
    target_net.eval()

    online_params = list(online_net.parameters())
    target_params = list(target_net.parameters())

    optimizer = torch.optim.AdamW(
        online_params, lr=tr_cfg.lr, weight_decay=tr_cfg.weight_decay
    )
    buffer = TemporalGroupedReplayBuffer(
        tr_cfg.buffer_capacity, sim_cfg, total_batch_size=tr_cfg.batch_size, num_groups=3
    )

    eval_seeds = [tr_cfg.eval_seed_offset + i for i in range(tr_cfg.eval_days)]
    csv_path = os.path.join(tr_cfg.save_dir, "metrics.csv")
    best_eval_awt = float("inf")
    total_steps = 0
    last_eval_sec = 0.0

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "episode", "total_steps", "eps", "train_awt", "train_p95",
            "eval_awt", "eval_aswt", "eval_p95", "eval_ajt",
            "eval_skips", "eval_multicar", "mean_loss", "ep_time_sec", "conflict_rate"
        ])

    for ep in range(1, tr_cfg.num_episodes + 1):
        t0 = time.perf_counter()
        t_grad_total = 0.0
        frac = min(1.0, (ep - 1) / max(1, tr_cfg.eps_decay_episodes))
        eps = tr_cfg.eps_start + frac * (tr_cfg.eps_end - tr_cfg.eps_start)

        day_seed = tr_cfg.train_seed_offset + ep
        obs, mask = env.reset(day_seed=day_seed)
        done = False
        losses: List[float] = []
        conflict_rates: List[float] = []

        while not done:
            t_state = env.t_now
            action = select_action(
                online_net, obs, mask, eps, tr_cfg.explore_done_prob, device, rng
            )
            next_obs, next_mask, reward, dt, done, info = env.step(action)
            buffer.add(t_state, obs, mask, action, reward, dt, next_obs, next_mask, done)
            obs, mask = next_obs, next_mask
            total_steps += 1

            if buffer.total_size >= tr_cfg.warmup_steps and total_steps % tr_cfg.train_freq == 0:
                tg0 = time.perf_counter()
                loss_val, c_rate = pcgrad_update(
                    online_net, target_net, online_params, target_params,
                    optimizer, buffer, sim_cfg, tr_cfg, device, rng,
                )
                losses.append(loss_val)
                conflict_rates.append(c_rate)
                t_grad_total += time.perf_counter() - tg0

        ep_sec = time.perf_counter() - t0
        sim_sec = ep_sec - t_grad_total
        mean_loss = float(np.mean(losses)) if losses else 0.0
        mean_conflict = float(np.mean(conflict_rates)) if conflict_rates else 0.0
        eval_res = None

        remaining_eps = tr_cfg.num_episodes - ep
        remaining_evals = sum(
            1
            for e in range(ep + 1, tr_cfg.num_episodes + 1)
            if e % tr_cfg.eval_every == 0 or e == tr_cfg.num_episodes
        )

        if ep == 1 or ep % tr_cfg.eval_every == 0 or ep == tr_cfg.num_episodes:
            te0 = time.perf_counter()
            eval_res = evaluate_policy(online_net, eval_seeds, device, eval_env)
            last_eval_sec = time.perf_counter() - te0
            eta_min = (remaining_eps * ep_sec + remaining_evals * last_eval_sec) / 60.0

            if eval_res["awt"] < best_eval_awt:
                best_eval_awt = eval_res["awt"]
                torch.save(online_net.state_dict(), os.path.join(tr_cfg.save_dir, "best_model.pt"))

            print(
                f"Ep {ep:3d}/{tr_cfg.num_episodes} | steps={total_steps:7d} | eps={eps:.2f} | "
                f"train_AWT={info['awt']:5.1f}s | eval_AWT={eval_res['awt']:5.1f}s | "
                f"eval_P95={eval_res['p95_wait']:5.1f}s | multicar={eval_res['multi_car_dispatches']:4.0f} | "
                f"loss={mean_loss:.4f} | conf={mean_conflict:.2f} | "
                f"ep={ep_sec:.1f}s (sim={sim_sec:.1f}s grad={t_grad_total:.1f}s) eval={last_eval_sec:.1f}s | ETA~{eta_min:.1f}m",
                flush=True,
            )
        else:
            eta_min = (remaining_eps * ep_sec + remaining_evals * last_eval_sec) / 60.0
            print(
                f"Ep {ep:3d}/{tr_cfg.num_episodes} | steps={total_steps:7d} | eps={eps:.2f} | "
                f"train_AWT={info['awt']:5.1f}s | train_P95={info['p95_wait']:5.1f}s | "
                f"loss={mean_loss:.4f} | conf={mean_conflict:.2f} | "
                f"ep={ep_sec:.1f}s (sim={sim_sec:.1f}s grad={t_grad_total:.1f}s) | ETA~{eta_min:.1f}m",
                flush=True,
            )

        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ep, total_steps, f"{eps:.4f}", f"{info['awt']:.2f}", f"{info['p95_wait']:.2f}",
                f"{eval_res['awt']:.2f}" if eval_res else "",
                f"{eval_res['aswt']:.1f}" if eval_res else "",
                f"{eval_res['p95_wait']:.2f}" if eval_res else "",
                f"{eval_res['ajt']:.2f}" if eval_res else "",
                f"{eval_res['full_car_skips']:.1f}" if eval_res else "",
                f"{eval_res['multi_car_dispatches']:.1f}" if eval_res else "",
                f"{mean_loss:.5f}", f"{ep_sec:.2f}", f"{mean_conflict:.4f}",
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["deepsets", "flat_mlp"], default="flat_mlp")
    parser.add_argument("--reward", choices=["squared", "linear"], default="squared")
    parser.add_argument("--ablate-time", action="store_true")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--eps-decay", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="runs/wan2024_s42")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-days", type=int, default=5)
    args = parser.parse_args()

    s_cfg = SimConfig(
        reward_mode=args.reward,
        reward_scale=1e4 if args.reward == "squared" else 1e2,
        ablate_time=args.ablate_time,
    )
    t_cfg = TrainConfig(
        arch=args.arch,
        num_episodes=args.episodes,
        eps_decay_episodes=args.eps_decay,
        seed=args.seed,
        save_dir=args.save_dir,
        train_freq=args.train_freq,
        tau_polyak=args.tau,
        eval_every=args.eval_every,
        eval_days=args.eval_days,
    )
    train(s_cfg, t_cfg, device_str=args.device)