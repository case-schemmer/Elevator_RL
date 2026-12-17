from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from config import SimConfig


@dataclass
class WorkerProfile:
    worker_id: int
    home_floor: int
    t_arrive: float
    t_depart: float
    # Pre-seeded list of (m_w_sec, meeting_floor, m_t_sec)
    meetings: List[Tuple[float, int, float]]


def generate_workday(cfg: SimConfig, day_seed: int) -> List[WorkerProfile]:
    """Deterministically generate all worker profiles for a given day seed."""
    rng = np.random.default_rng(day_seed)
    p = cfg.num_people
    n = cfg.num_floors
    k_meet = cfg.max_meetings_per_worker

    # Uniform home floor in [2, n]
    home_floors = rng.integers(2, n + 1, size=p)

    # Gaussian arrivals around 9:00 AM (0s) and departures around 5:00 PM (28800s)
    # Allows pre-9am arrivals and post-5pm departures; enforces minimum stay.
    t_arrives = rng.normal(cfg.arrival_mean_sec, cfg.arrival_sigma_sec, size=p)
    t_departs = rng.normal(cfg.departure_mean_sec, cfg.departure_sigma_sec, size=p)
    t_departs = np.maximum(t_departs, t_arrives + cfg.min_workday_sec)

    # Pre-draw meeting wait durations, durations, and target floors (!= home_floor)
    mw_all = rng.uniform(cfg.mw_min_sec, cfg.mw_max_sec, size=(p, k_meet))
    mt_all = rng.uniform(cfg.mt_min_sec, cfg.mt_max_sec, size=(p, k_meet))

    # Draw meeting floor from {2, ..., n} \ {home_floor}
    raw_floors = rng.integers(2, n, size=(p, k_meet))  # n - 2 choices: 2 .. n-1
    meet_floors = np.where(raw_floors >= home_floors[:, None], raw_floors + 1, raw_floors)

    workers: List[WorkerProfile] = []
    for u in range(p):
        meetings = [
            (float(mw_all[u, j]), int(meet_floors[u, j]), float(mt_all[u, j]))
            for j in range(k_meet)
        ]
        workers.append(
            WorkerProfile(
                worker_id=u,
                home_floor=int(home_floors[u]),
                t_arrive=float(t_arrives[u]),
                t_depart=float(t_departs[u]),
                meetings=meetings,
            )
        )
    return workers