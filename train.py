import argparse
import csv
import os
import time
from typing import Dict
import numpy as np
import torch
import torch.nn.functional as F

from config import SimConfig, TrainConfig
from models import build_q_network
from replay_buffer import SMDPReplayBuffer
from simulator import ElevatorSMDP


def get_device(requested: str = "cpu") -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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
    sim_cfg: SimConfig,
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


def train(sim_cfg: SimConfig, tr_cfg: TrainConfig, device_str: str = "cpu") -> None:
    os.makedirs(tr_cfg.save_dir, exist_ok=True)
    device = get_device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)

    print(
        f"Training {tr_cfg.arch} D3QN on {device} | train_freq={tr_cfg.train_freq} | "
        f"eval_every={tr_cfg.eval_every} | ablate_time={sim_cfg.ablate_time} | reward={sim_cfg.reward_mode}",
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
    buffer = SMDPReplayBuffer(tr_cfg.buffer_capacity, sim_cfg, batch_size=tr_cfg.batch_size)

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
            "eval_skips", "eval_multicar", "mean_loss", "ep_time_sec"
        ])

    for ep in range(1, tr_cfg.num_episodes + 1):
        t0 = time.perf_counter()
        t_grad_total = 0.0
        frac = min(1.0, (ep - 1) / max(1, tr_cfg.eps_decay_episodes))
        eps = tr_cfg.eps_start + frac * (tr_cfg.eps_end - tr_cfg.eps_start)

        day_seed = tr_cfg.train_seed_offset + ep
        obs, mask = env.reset(day_seed=day_seed)
        done = False
        losses = []

        while not done:
            action = select_action(
                online_net, obs, mask, eps, tr_cfg.explore_done_prob, device, rng
            )
            next_obs, next_mask, reward, dt, done, info = env.step(action)
            buffer.add(obs, mask, action, reward, dt, next_obs, next_mask, done)
            obs, mask = next_obs, next_mask
            total_steps += 1

            if buffer.size >= tr_cfg.warmup_steps and total_steps % tr_cfg.train_freq == 0:
                tg0 = time.perf_counter()
                (
                    sg, sc, sk, mk, act, rew, dts,
                    nsg, nsc, nsk, nmk, dns,
                ) = buffer.sample(tr_cfg.batch_size, device, rng)

                q_pred = online_net(sg, sc, sk, mk).gather(1, act.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    next_act = online_net(nsg, nsc, nsk, nmk).argmax(dim=-1, keepdim=True)
                    next_q = target_net(nsg, nsc, nsk, nmk).gather(1, next_act).squeeze(1)
                    gammas = torch.exp(-sim_cfg.beta * dts)
                    targets = rew + (1.0 - dns) * gammas * next_q

                loss = F.smooth_l1_loss(q_pred, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online_params, tr_cfg.grad_clip)
                optimizer.step()
                losses.append(float(loss.item()))

                with torch.no_grad():
                    torch._foreach_lerp_(target_params, online_params, tr_cfg.tau_polyak)
                t_grad_total += time.perf_counter() - tg0

        ep_sec = time.perf_counter() - t0
        sim_sec = ep_sec - t_grad_total
        mean_loss = float(np.mean(losses)) if losses else 0.0
        eval_res = None

        remaining_eps = tr_cfg.num_episodes - ep
        remaining_evals = sum(
            1
            for e in range(ep + 1, tr_cfg.num_episodes + 1)
            if e % tr_cfg.eval_every == 0 or e == tr_cfg.num_episodes
        )

        if ep == 1 or ep % tr_cfg.eval_every == 0 or ep == tr_cfg.num_episodes:
            te0 = time.perf_counter()
            eval_res = evaluate_policy(online_net, sim_cfg, eval_seeds, device, eval_env)
            last_eval_sec = time.perf_counter() - te0
            eta_min = (remaining_eps * ep_sec + remaining_evals * last_eval_sec) / 60.0

            if eval_res["awt"] < best_eval_awt:
                best_eval_awt = eval_res["awt"]
                torch.save(online_net.state_dict(), os.path.join(tr_cfg.save_dir, "best_model.pt"))

            print(
                f"Ep {ep:3d}/{tr_cfg.num_episodes} | steps={total_steps:7d} | eps={eps:.2f} | "
                f"train_AWT={info['awt']:5.1f}s | eval_AWT={eval_res['awt']:5.1f}s | "
                f"eval_P95={eval_res['p95_wait']:5.1f}s | multicar={eval_res['multi_car_dispatches']:4.0f} | "
                f"loss={mean_loss:.4f} | ep={ep_sec:.1f}s (sim={sim_sec:.1f}s grad={t_grad_total:.1f}s) "
                f"eval={last_eval_sec:.1f}s | ETA~{eta_min:.1f}m",
                flush=True,
            )
        else:
            eta_min = (remaining_eps * ep_sec + remaining_evals * last_eval_sec) / 60.0
            print(
                f"Ep {ep:3d}/{tr_cfg.num_episodes} | steps={total_steps:7d} | eps={eps:.2f} | "
                f"train_AWT={info['awt']:5.1f}s | train_P95={info['p95_wait']:5.1f}s | "
                f"loss={mean_loss:.4f} | ep={ep_sec:.1f}s (sim={sim_sec:.1f}s grad={t_grad_total:.1f}s) "
                f"| ETA~{eta_min:.1f}m",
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
                f"{mean_loss:.5f}", f"{ep_sec:.2f}",
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["deepsets", "flat_mlp"], default="deepsets")
    parser.add_argument("--reward", choices=["squared", "linear"], default="squared")
    parser.add_argument("--ablate-time", action="store_true")
    parser.add_argument("--episodes", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="runs/deepsets_d3qn")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--train-freq", type=int, default=4)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--eval-every", type=int, default=10)
    args = parser.parse_args()

    s_cfg = SimConfig(
        reward_mode=args.reward,
        reward_scale=1e4 if args.reward == "squared" else 1e2,
        ablate_time=args.ablate_time,
    )
    t_cfg = TrainConfig(
        arch=args.arch,
        num_episodes=args.episodes,
        seed=args.seed,
        save_dir=args.save_dir,
        train_freq=args.train_freq,
        tau_polyak=args.tau,
        eval_every=args.eval_every,
    )
    train(s_cfg, t_cfg, device_str=args.device)