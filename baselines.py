from collections import deque
import math
from typing import Deque, Dict, Optional, Set, Tuple
import numpy as np
import torch

from config import SimConfig
from models import build_q_network
from physics import ElevatorCar, HallCall, estimate_call_metrics
from simulator import ElevatorSMDP


class BasePolicy:
    """Common interface for all heuristic, DP, and RL elevator dispatchers."""

    name: str = "BasePolicy"

    def reset(self, env: ElevatorSMDP) -> None:
        pass

    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        raise NotImplementedError


class RandomPolicy(BasePolicy):
    """Single-car uniform random assignment among valid cars."""

    def __init__(self, seed: int = 0):
        self.name = "Random"
        self._base_seed = seed
        self._rng = np.random.default_rng(seed)

    def reset(self, env: ElevatorSMDP) -> None:
        pass

    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        done_idx = len(mask) - 1
        if mask[done_idx]:
            return done_idx
        valid_cars = np.flatnonzero(mask[:done_idx])
        return int(self._rng.choice(valid_cars))


class NearestCarPolicy(BasePolicy):
    """
    Standard elevator Nearest Car (Figure of Suitability) heuristic using only
    observable shaft position, travel direction, and cab load.
    """

    def __init__(self):
        self.name = "Nearest Car"

    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        done_idx = len(mask) - 1
        if mask[done_idx]:
            return done_idx

        call = env.current_call
        assert call is not None
        call_floor, call_dir = call
        n_floors = env.cfg.num_floors
        cap = env.cfg.car_capacity

        best_car = -1
        best_fs = -1e9

        for cid in range(done_idx):
            if not mask[cid]:
                continue
            car = env.cars[cid]
            eff_floor = car.floor + car.direction if car.state == "MOVING" else car.floor
            dist = abs(eff_floor - call_floor)

            # Textbook Figure of Suitability (Barney / Strakosch)
            if car.direction == 0:
                fs = (n_floors + 1) - dist
            else:
                moving_toward = (
                    (car.direction == 1 and call_floor >= eff_floor)
                    or (car.direction == -1 and call_floor <= eff_floor)
                )
                if moving_toward:
                    if car.direction == call_dir:
                        fs = (n_floors + 2) - dist
                    else:
                        fs = (n_floors + 1) - dist
                else:
                    fs = 1.0 - 0.01 * dist

            # Mild penalty for nearly full cars so FS does not blindly pick full cabs
            if car.load >= cap:
                fs -= n_floors
            else:
                fs -= 2.0 * (car.load / cap)

            if fs > best_fs:
                best_fs = fs
                best_car = cid

        return best_car


class ObservableETDPolicy(BasePolicy):
    """
    Myopic Estimated Time to Destination / Pickup heuristic using strictly
    observable SCAN ETA plus observable marginal delay proxy.
    """

    def __init__(self):
        self.name = "Observable ETD"

    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        done_idx = len(mask) - 1
        if mask[done_idx]:
            return done_idx

        call = env.current_call
        assert call is not None
        t_now = env.t_now
        cfg = env.cfg

        best_car = -1
        best_cost = float("inf")
        for cid in range(done_idx):
            if not mask[cid]:
                continue
            eta, _, marginal_delay = estimate_call_metrics(env.cars[cid], call, t_now, cfg)
            cost = eta + marginal_delay
            if cost < best_cost:
                best_cost = cost
                best_car = cid
        return best_car


class _ObservableTrafficEstimator:
    """
    Strictly observable sliding-window Poisson hall-call rate estimator.
    Observes ONLY hall-button illumination timestamps (never queue lengths).
    """

    def __init__(self, num_floors: int, window_sec: float = 300.0):
        self.num_floors = num_floors
        self.num_upper = max(1, num_floors - 1)
        self.window_sec = window_sec
        self.lobby_up_times: Deque[float] = deque()
        self.inter_up_times: Deque[float] = deque()
        self.down_times: Deque[float] = deque()
        self.t_start: Optional[float] = None
        self._last_seen_call: Optional[Tuple[float, HallCall]] = None

    def reset(self) -> None:
        self.lobby_up_times.clear()
        self.inter_up_times.clear()
        self.down_times.clear()
        self.t_start = None
        self._last_seen_call = None

    def observe_call(self, t_now: float, call: HallCall) -> None:
        key = (t_now, call)
        if key == self._last_seen_call:
            return
        self._last_seen_call = key

        if self.t_start is None:
            self.t_start = t_now

        floor, direction = call
        if floor == 1 and direction == 1:
            self.lobby_up_times.append(t_now)
        elif direction == 1:
            self.inter_up_times.append(t_now)
        else:
            self.down_times.append(t_now)

        cutoff = t_now - self.window_sec
        while self.lobby_up_times and self.lobby_up_times[0] < cutoff:
            self.lobby_up_times.popleft()
        while self.inter_up_times and self.inter_up_times[0] < cutoff:
            self.inter_up_times.popleft()
        while self.down_times and self.down_times[0] < cutoff:
            self.down_times.popleft()

    def get_rates(self, t_now: float) -> Tuple[float, float, float]:
        """Returns per-floor arrival rates (lobby_up, upper_floor_up, upper_floor_down) in pax/s."""
        if self.t_start is None:
            return 0.05, 0.002, 0.002
        span = max(30.0, min(self.window_sec, t_now - self.t_start))
        # Bayesian smoothing toward low prior prevents zero-rate degeneracy early in the day
        lam_lobby = (len(self.lobby_up_times) + 0.5) / span
        lam_up = (len(self.inter_up_times) + 0.5) / (span * self.num_upper)
        lam_down = (len(self.down_times) + 0.5) / (span * self.num_upper)
        return lam_lobby, lam_up, lam_down


class NikovskiBrandDPPolicy(BasePolicy):
    """
    Analytical Dynamic Programming baseline inspired by Nikovski & Brand (2003),
    adapted for finite-capacity cars and strictly observable elevator sensors.

    For each candidate car i, evaluates the expected waiting cost J_DP(i) along
    its Selective Collective (SCAN) trajectory by propagating:
      - expected arrival time E[T_m]
      - arrival time variance Var[T_m] induced by stochastic future hall calls
      - expected cab load E[L_m] and finite-capacity overflow risk
    and assigns the call to argmin_i [J_DP(i U {c}) - J_DP(i)].
    """

    def __init__(
        self,
        overflow_penalty_sec: float = 45.0,
        future_call_weight: float = 0.5,
        onboard_delay_weight: float = 0.15,
    ):
        self.name = "Nikovski-Brand DP"
        self.overflow_penalty_sec = overflow_penalty_sec
        self.future_call_weight = future_call_weight
        self.onboard_delay_weight = onboard_delay_weight
        self._estimator: Optional[_ObservableTrafficEstimator] = None

    def reset(self, env: ElevatorSMDP) -> None:
        self._estimator = _ObservableTrafficEstimator(
            num_floors=env.cfg.num_floors,
            window_sec=env.cfg.rolling_window_sec,
        )

    def _eval_car_dp_cost(
        self,
        car: ElevatorCar,
        hall_calls: Set[HallCall],
        t_now: float,
        lit_times: Dict[HallCall, float],
        rates: Tuple[float, float, float],
        cfg: SimConfig,
    ) -> float:
        """
        Dynamic programming expectation of total waiting cost over a car's SCAN
        sweep given observable car_calls, assigned hall_calls, and cab load.
        """
        rem_car = set(car.car_call_floors)
        rem_hall = set(hall_calls)
        if not rem_car and not rem_hall:
            return 0.0

        n_floors = cfg.num_floors
        cap = float(cfg.car_capacity)
        k_cars = float(cfg.num_cars)
        t_floor = cfg.t_floor
        t_fixed_stop = cfg.t_accel + cfg.t_door
        t_pax = cfg.t_pax
        squared = cfg.reward_mode == "squared"
        lam_lobby, lam_up, lam_down = rates

        if car.state == "MOVING":
            cur_f = max(1, min(n_floors, car.floor + car.direction))
            mu_t = max(0.0, car.t_state_end - t_now)
        elif car.state == "DOORS":
            cur_f = car.floor
            mu_t = max(0.0, car.t_state_end - t_now)
        else:
            cur_f = car.floor
            mu_t = 0.0

        d = car.direction
        if d == 0:
            all_f = rem_car | {f for f, _ in rem_hall}
            nearest_f = min(all_f, key=lambda x: abs(x - cur_f))
            if nearest_f > cur_f:
                d = 1
            elif nearest_f < cur_f:
                d = -1
            else:
                d = next((hd for hf, hd in rem_hall if hf == cur_f), 1)

        var_t = 0.0
        exp_load = float(car.load)
        rem_car_stops = len(rem_car)
        total_cost = 0.0
        fut_dwell_est = t_fixed_stop + t_pax * 1.5
        overflow_pen = self.overflow_penalty_sec

        for sweep in range(4):
            if not rem_car and not rem_hall:
                break

            if d == 1:
                candidates = [f for f in rem_car if f >= cur_f]
                candidates.extend(f for f, _ in rem_hall if f >= cur_f)
                if not candidates:
                    d = -1
                    continue
                end_f = max(candidates)
                step_dir = 1
            else:
                candidates = [f for f in rem_car if f <= cur_f]
                candidates.extend(f for f, _ in rem_hall if f <= cur_f)
                if not candidates:
                    d = 1
                    continue
                end_f = min(candidates)
                step_dir = -1

            f = cur_f
            while True:
                if f != cur_f:
                    mu_t += t_floor

                is_car_stop = f in rem_car
                is_hall_stop = (f, d) in rem_hall

                if is_car_stop:
                    rem_car.remove(f)
                    if rem_car_stops > 0:
                        n_alight = exp_load / rem_car_stops
                        rem_car_stops -= 1
                    else:
                        n_alight = 0.0
                    # Small onboard delay term prevents pathological detours
                    if self.onboard_delay_weight > 0.0 and n_alight > 0.0:
                        if squared:
                            total_cost += self.onboard_delay_weight * n_alight * (mu_t * mu_t + var_t)
                        else:
                            total_cost += self.onboard_delay_weight * n_alight * mu_t
                else:
                    n_alight = 0.0

                lam = lam_lobby if (f == 1 and d == 1) else (lam_up if d == 1 else lam_down)

                if is_hall_stop:
                    rem_hall.remove((f, d))
                    w0 = max(0.0, t_now - lit_times.get((f, d), t_now))
                    # Observable Poisson expectation of queue size at pickup
                    q_est = 1.0 + lam * (w0 + mu_t)
                    load_after_alight = max(0.0, exp_load - n_alight)
                    space = max(0.0, cap - load_after_alight)

                    n_board = min(q_est, space)
                    n_over = max(0.0, q_est - space)

                    w_tot = w0 + mu_t
                    if squared:
                        second_mom = w_tot * w_tot + var_t
                        # First waiter waited full (w0 + T); additional arrivals uniform on [0, w0 + T]
                        if n_board >= 1.0:
                            total_cost += second_mom + (n_board - 1.0) * (second_mom / 3.0)
                        elif n_board > 0.0:
                            total_cost += n_board * second_mom
                        if n_over > 0.0:
                            w_over = w_tot + overflow_pen
                            total_cost += n_over * (w_over * w_over + var_t)
                    else:
                        if n_board >= 1.0:
                            total_cost += w_tot + (n_board - 1.0) * (0.5 * w_tot)
                        elif n_board > 0.0:
                            total_cost += n_board * w_tot
                        if n_over > 0.0:
                            total_cost += n_over * (w_tot + overflow_pen)

                    exp_load = load_after_alight + n_board
                    mu_t += t_fixed_stop + t_pax * (n_alight + n_board)

                elif is_car_stop:
                    exp_load = max(0.0, exp_load - n_alight)
                    mu_t += t_fixed_stop + t_pax * n_alight

                elif (f != cur_f or sweep == 0) and exp_load < cap - 0.5:
                    # Stochastic future hall-call stop along remaining trajectory
                    if (d == 1 and f < n_floors) or (d == -1 and f > 1):
                        p_stop = 1.0 - math.exp(-(lam / k_cars) * mu_t)
                        if p_stop > 1e-4:
                            if self.future_call_weight > 0.0:
                                if squared:
                                    total_cost += self.future_call_weight * p_stop * ((mu_t * mu_t + var_t) / 3.0)
                                else:
                                    total_cost += self.future_call_weight * p_stop * (0.5 * mu_t)
                            mu_t += p_stop * fut_dwell_est
                            var_t += p_stop * (1.0 - p_stop) * (fut_dwell_est * fut_dwell_est)
                            exp_load = min(cap, exp_load + p_stop * 1.2)

                if f == end_f:
                    break
                f += step_dir

            cur_f = end_f
            d = -d

        return total_cost

    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        done_idx = len(mask) - 1
        if mask[done_idx]:
            return done_idx

        call = env.current_call
        assert call is not None
        t_now = env.t_now
        cfg = env.cfg

        if self._estimator is None:
            self.reset(env)
        assert self._estimator is not None
        self._estimator.observe_call(t_now, call)
        rates = self._estimator.get_rates(t_now)

        lit_times = env.hall_button_lit_time
        best_car = -1
        best_marginal = float("inf")

        for cid in range(done_idx):
            if not mask[cid]:
                continue
            car = env.cars[cid]
            base_halls = car.assigned_hall_calls
            if call in base_halls:
                marginal = 0.0
            else:
                base_cost = self._eval_car_dp_cost(car, base_halls, t_now, lit_times, rates, cfg)
                new_cost = self._eval_car_dp_cost(car, base_halls | {call}, t_now, lit_times, rates, cfg)
                marginal = new_cost - base_cost

            if marginal < best_marginal:
                best_marginal = marginal
                best_car = cid

        return best_car


class RLPolicy(BasePolicy):
    """Greedy evaluation wrapper for any trained D3QN checkpoint."""

    def __init__(
        self,
        name: str,
        checkpoint_path: str,
        arch: str,
        sim_cfg: SimConfig,
        hidden_dim: int = 64,
        device: str = "cpu",
    ):
        self.name = name
        self.arch = arch
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device)
        self.net = build_q_network(sim_cfg, arch, hidden_dim).to(self.device)
        state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.net.load_state_dict(state_dict)
        self.net.eval()

    @torch.inference_mode()
    def select_action(
        self, env: ElevatorSMDP, obs: Dict[str, np.ndarray], mask: np.ndarray
    ) -> int:
        sg = torch.from_numpy(obs["global"]).unsqueeze(0)
        sc = torch.from_numpy(obs["call"]).unsqueeze(0)
        sk = torch.from_numpy(obs["cars"]).unsqueeze(0)
        mk = torch.from_numpy(mask).unsqueeze(0)
        if self.device.type != "cpu":
            sg, sc, sk, mk = sg.to(self.device), sc.to(self.device), sk.to(self.device), mk.to(self.device)
        q = self.net(sg, sc, sk, mk)
        return int(q.argmax(dim=-1).item())