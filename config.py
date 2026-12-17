from dataclasses import dataclass


@dataclass
class SimConfig:
    # Building & fleet
    num_floors: int = 26
    num_cars: int = 6
    car_capacity: int = 20

    # Elevator kinematics (seconds)
    t_floor: float = 1.5      # cruise time per floor
    t_accel: float = 2.5      # start + stop accel/decel overhead per stop
    t_door: float = 4.0       # door open + close cycle per stop
    t_pax: float = 1.0        # per-passenger boarding or alighting time
    nominal_pax_per_stop: float = 2.0  # observable nominal stop load for ETA

    # Workday population & schedule (seconds; t=0 is 9:00 AM, t=28800 is 5:00 PM)
    num_people: int = 1500
    workday_sec: float = 8.0 * 3600.0
    arrival_mean_sec: float = 0.0
    departure_mean_sec: float = 8.0 * 3600.0
    arrival_sigma_sec: float = 20.0 * 60.0
    departure_sigma_sec: float = 20.0 * 60.0
    min_workday_sec: float = 30.0 * 60.0

    # Inter-floor meeting intervals (seconds)
    mw_min_sec: float = 30.0 * 60.0
    mw_max_sec: float = 120.0 * 60.0
    mt_min_sec: float = 5.0 * 60.0
    mt_max_sec: float = 60.0 * 60.0
    max_meetings_per_worker: int = 24  # upper bound for fixed-size RNG draw

    # SMDP & observability settings
    rolling_window_sec: float = 300.0  # 5-minute window for lobby cab-load stats
    reward_mode: str = "squared"       # "squared" (primary) or "linear" (ablation)
    reward_scale: float = 1e4          # 1e4 for squared wait, 1e2 for linear wait
    beta: float = 0.005                # continuous-time discount rate (s^-1)
    ablate_time: bool = False          # True zeroes time-of-day features (H3)

    # State dimensions (kept explicit for network construction)
    global_dim: int = 8
    call_dim: int = 5
    car_dim: int = 19


@dataclass
class TrainConfig:
    arch: str = "deepsets"             # "deepsets" (proposed) or "flat_mlp" (H2)
    hidden_dim: int = 64
    num_episodes: int = 250            # simulated workdays
    buffer_capacity: int = 400_000
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 10.0
    tau_polyak: float = 0.005          # soft target update rate
    train_freq: int = 4                # 1 gradient step every N env steps
    warmup_steps: int = 10_000         # fill replay buffer before gradient updates
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_episodes: int = 120
    explore_done_prob: float = 0.75    # prevents random exploration spamming all 6 cars
    eval_every: int = 10
    eval_days: int = 5                 # held-out test days (seeds 10000..10004)
    eval_seed_offset: int = 10_000
    train_seed_offset: int = 0
    seed: int = 42
    save_dir: str = "runs/deepsets_d3qn"