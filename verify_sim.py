import time
import numpy as np

from config import SimConfig
from simulator import ElevatorSMDP


def random_policy(obs, mask, rng):
    valid = np.flatnonzero(mask)
    done_idx = len(mask) - 1
    if mask[done_idx]:
        return done_idx
    return int(rng.choice(valid))


def nearest_car_policy(obs, mask):
    done_idx = len(mask) - 1
    if mask[done_idx]:
        return done_idx
    cars = obs["cars"]
    # Index 16 is normalized ETA (eta / 120s); pick valid car with smallest ETA
    etas = cars[:, 16].copy()
    etas[~mask[:-1]] = 1e9
    return int(np.argmin(etas))


def observable_etd_policy(obs, mask):
    done_idx = len(mask) - 1
    if mask[done_idx]:
        return done_idx
    cars = obs["cars"]
    # Minimize observable ETA + observable marginal delay on existing stops
    cost = cars[:, 16] + cars[:, 17]
    cost[~mask[:-1]] = 1e9
    return int(np.argmin(cost))


def run_benchmark(name: str, policy_fn, seeds=(0, 1, 2)):
    cfg = SimConfig()
    env = ElevatorSMDP(cfg)
    t0 = time.perf_counter()
    results = []

    for seed in seeds:
        obs, mask = env.reset(day_seed=seed)
        done = False
        while not done:
            action = policy_fn(obs, mask)
            obs, mask, _, _, done, info = env.step(action)

        assert int(info["completed_departures"]) == cfg.num_people, (
            f"Stranded workers! {info['completed_departures']} != {cfg.num_people}"
        )
        assert len(env.active_waiters) == 0, "Waiters still stuck at episode end!"
        results.append(info)

    elapsed = (time.perf_counter() - t0) / len(seeds)
    mean = lambda k: np.mean([r[k] for r in results])
    print(
        f"[{name:15s}] "
        f"AWT={mean('awt'):5.1f}s | "
        f"ASWT={mean('aswt'):7.0f}s^2 | "
        f"P95={mean('p95_wait'):5.1f}s | "
        f"AJT={mean('ajt'):5.1f}s | "
        f"Trips={mean('total_trips'):.0f} | "
        f"Epochs={mean('decision_epochs'):.0f} | "
        f"Skips={mean('full_car_skips'):.0f} | "
        f"{elapsed:.2f}s/day"
    )


if __name__ == "__main__":
    rng = np.random.default_rng(123)
    print("Verifying discrete-event physics across 3 seeded workdays (n=26, k=6, p=1500, sigma=20m)...")
    run_benchmark("Random", lambda o, m: random_policy(o, m, rng))
    run_benchmark("Nearest Car", nearest_car_policy)
    run_benchmark("Observable ETD", observable_etd_policy)