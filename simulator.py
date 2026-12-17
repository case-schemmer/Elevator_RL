import heapq
import math
from collections import defaultdict, deque
from typing import Deque, Dict, List, Optional, Set, Tuple
import numpy as np

from config import SimConfig
from day_generator import WorkerProfile, generate_workday
from physics import ElevatorCar, HallCall, PassengerTrip, estimate_call_metrics

# Event types (ordered for deterministic tie-breaking at identical timestamps)
EVT_CAR_ARRIVAL = 0
EVT_CAR_DOORS_CLOSE = 1
EVT_PASSENGER_CALL = 2


def _discounted_wait_integral(
    t_m: float,
    a: float,
    b: float,
    t_call: float,
    beta: float,
    mode: str,
) -> float:
    """
    Exact closed-form integral over [a, b] (with t_m <= a <= b) discounted back to t_m:
      linear:  int_a^b exp(-beta * (t - t_m)) dt
      squared: int_a^b 2 * (t - t_call) * exp(-beta * (t - t_m)) dt
    """
    if b <= a:
        return 0.0

    if beta <= 1e-12:
        if mode == "linear":
            return b - a
        return (b - t_call) ** 2 - (a - t_call) ** 2

    ea = math.exp(-beta * (a - t_m))
    eb = math.exp(-beta * (b - t_m))
    if mode == "linear":
        return (ea - eb) / beta

    inv_beta = 1.0 / beta
    term_a = ((a - t_call) + inv_beta) * ea
    term_b = ((b - t_call) + inv_beta) * eb
    return (2.0 * inv_beta) * (term_a - term_b)


class ElevatorSMDP:
    """Discrete-event Semi-Markov Decision Process for multi-elevator dispatching."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.done_action = cfg.num_cars
        self.num_actions = cfg.num_cars + 1

        # Floor zone boundaries for 4 equal-ish spatial density buckets (1-indexed)
        n = cfg.num_floors
        q1 = n // 4 + (1 if n % 4 >= 1 else 0)
        q2 = q1 + n // 4 + (1 if n % 4 >= 2 else 0)
        q3 = q2 + n // 4 + (1 if n % 4 >= 3 else 0)
        self._zone_bounds = (q1, q2, q3, n)

        self._init_empty_state()

    def _init_empty_state(self) -> None:
        self.t_now: float = 0.0
        self.t_last_decision: float = 0.0
        self.event_seq: int = 0
        self.event_heap: List[Tuple[float, int, int, object]] = []

        self.workers: List[WorkerProfile] = []
        self.worker_meeting_idx: List[int] = []
        self.completed_departures: int = 0

        self.cars: List[ElevatorCar] = [
            ElevatorCar(car_id=i, floor=1) for i in range(self.cfg.num_cars)
        ]

        # Hall-call queues (hidden from policy; ground truth for physics & reward)
        self.waiting_queues: Dict[HallCall, Deque[PassengerTrip]] = defaultdict(deque)
        self.active_waiters: Set[PassengerTrip] = set()

        # Observable hall-button & assignment tables
        self.hall_button_lit_time: Dict[HallCall, float] = {}
        self.assigned_cars: Dict[HallCall, Set[int]] = defaultdict(set)

        # Observable 5-min rolling cab load history at Lobby (Floor 1)
        self.lobby_dep_loads: Deque[Tuple[float, float]] = deque()
        self.lobby_arr_loads: Deque[Tuple[float, float]] = deque()

        # Decision-epoch state for multi-car sequential assignment
        self.pending_decisions: Deque[Tuple[HallCall, Optional[int]]] = deque()
        self.current_call: Optional[HallCall] = None
        self.current_bypass_car: Optional[int] = None
        self.newly_assigned_in_epoch: List[int] = []

        # Reward accumulator between consecutive physics advances
        self._boarded_cost_since_epoch: float = 0.0

        # Episode metrics
        self.wait_times: List[float] = []
        self.journey_times: List[float] = []
        self.wait_timestamps: List[float] = []
        self.total_floors_traveled: int = 0
        self.full_car_skips: int = 0
        self.overflow_events: int = 0
        self.decision_epochs: int = 0
        self.multi_car_dispatches: int = 0
        self.episode_done: bool = False

    def _push_event(self, t: float, etype: int, payload: object) -> None:
        self.event_seq += 1
        heapq.heappush(self.event_heap, (t, etype, self.event_seq, payload))

    def reset(self, day_seed: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Reset simulator for a new seeded workday and advance to first hall call."""
        self._init_empty_state()
        self.workers = generate_workday(self.cfg, day_seed)
        self.worker_meeting_idx = [0] * len(self.workers)

        for w in self.workers:
            trip = PassengerTrip(
                worker_id=w.worker_id,
                origin=1,
                dest=w.home_floor,
                direction=1,
                t_call=w.t_arrive,
                kind="ARRIVE",
            )
            self._push_event(w.t_arrive, EVT_PASSENGER_CALL, trip)

        if self.event_heap:
            self.t_now = self.event_heap[0][0]
            self.t_last_decision = self.t_now

        self._advance_to_next_decision()
        return self._build_observation()

    def step(
        self, action: int
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, float, float, bool, Dict]:
        """
        Execute one action in {0..k-1, DONE}.
          - action < k: assign car `action` to current_call (micro-step, dt=0, r=0).
          - action == k (DONE): commit assignments and advance physics to next trigger.
        """
        if self.episode_done:
            raise RuntimeError("Called step() on a finished episode. Call reset().")

        call = self.current_call
        assert call is not None, "No active call at step()."

        if action != self.done_action:
            if not (0 <= action < self.cfg.num_cars):
                raise ValueError(f"Invalid car action: {action}")
            car = self.cars[action]
            car.assigned_hall_calls.add(call)
            self.assigned_cars[call].add(action)
            self.newly_assigned_in_epoch.append(action)

            obs, mask = self._build_observation()
            return obs, mask, 0.0, 0.0, False, {}

        # DONE chosen: verify at least one car is assigned to this call
        if len(self.assigned_cars[call]) == 0:
            raise ValueError("DONE selected with 0 cars assigned to active call.")

        if len(self.newly_assigned_in_epoch) > 1:
            self.multi_car_dispatches += 1

        # Wake any newly assigned IDLE cars (cars already at call floor wake first)
        wake_list = list(self.newly_assigned_in_epoch)
        wake_list.sort(key=lambda cid: abs(self.cars[cid].floor - call[0]))
        self.current_call = None
        self.current_bypass_car = None
        self.newly_assigned_in_epoch.clear()

        for cid in wake_list:
            car = self.cars[cid]
            if car.state == "IDLE" and call in car.assigned_hall_calls:
                self._wake_idle_car(car)

        # Advance physics until next decision epoch or end of day
        t_start = self.t_now
        self.t_last_decision = t_start
        self._boarded_cost_since_epoch = 0.0

        self._advance_to_next_decision()

        t_end = self.t_now
        dt = max(0.0, t_end - t_start)

        # Add continuous-time integral for passengers still waiting at t_end
        still_waiting_cost = 0.0
        beta = self.cfg.beta
        mode = self.cfg.reward_mode
        for pax in self.active_waiters:
            a = max(t_start, pax.t_call)
            if t_end > a:
                still_waiting_cost += _discounted_wait_integral(
                    t_start, a, t_end, pax.t_call, beta, mode
                )

        total_cost = self._boarded_cost_since_epoch + still_waiting_cost
        reward = -total_cost / self.cfg.reward_scale

        if self.episode_done:
            obs, mask = self._build_terminal_observation()
            info = self.get_metrics()
            return obs, mask, reward, dt, True, info

        obs, mask = self._build_observation()
        return obs, mask, reward, dt, False, {}

    # ------------------------------------------------------------------
    # Discrete-Event Physics Engine
    # ------------------------------------------------------------------

    def _advance_to_next_decision(self) -> None:
        while True:
            # First drain any queued decision triggers whose call still has waiters
            while self.pending_decisions:
                call, bypass_car = self.pending_decisions.popleft()
                if len(self.waiting_queues[call]) > 0:
                    self.current_call = call
                    self.current_bypass_car = bypass_car
                    self.decision_epochs += 1
                    return

            if not self.event_heap:
                self.episode_done = True
                return

            t_evt, etype, _, payload = heapq.heappop(self.event_heap)
            self.t_now = t_evt

            if etype == EVT_PASSENGER_CALL:
                self._handle_passenger_call(payload)
            elif etype == EVT_CAR_ARRIVAL:
                car_id, token = payload
                car = self.cars[car_id]
                if token == car.event_token:
                    self._handle_car_arrival(car)
            elif etype == EVT_CAR_DOORS_CLOSE:
                car_id, token = payload
                car = self.cars[car_id]
                if token == car.event_token:
                    self._handle_doors_close(car)

    def _handle_passenger_call(self, pax: PassengerTrip) -> None:
        call = (pax.origin, pax.direction)
        queue = self.waiting_queues[call]
        was_empty = len(queue) == 0

        queue.append(pax)
        self.active_waiters.add(pax)

        if was_empty:
            self.hall_button_lit_time[call] = self.t_now
            if len(self.assigned_cars[call]) == 0:
                self.pending_decisions.append((call, None))

    def _wake_idle_car(self, car: ElevatorCar) -> None:
        stops = car.all_stop_floors()
        if not stops:
            car.state = "IDLE"
            car.direction = 0
            return

        # If assigned a call at the car's current floor, serve immediately
        for d_try in (1, -1):
            if (car.floor, d_try) in car.assigned_hall_calls:
                car.direction = d_try
                self._serve_floor(car)
                return

        nearest = min(stops, key=lambda f: abs(f - car.floor))
        car.direction = 1 if nearest > car.floor else -1
        self._start_move_one_floor(car)

    def _start_move_one_floor(self, car: ElevatorCar) -> None:
        next_floor = car.floor + car.direction
        if not (1 <= next_floor <= self.cfg.num_floors):
            # Safety guard against shaft boundary
            car.direction = -car.direction
            next_floor = car.floor + car.direction
            if not (1 <= next_floor <= self.cfg.num_floors):
                car.state = "IDLE"
                car.direction = 0
                return

        car.state = "MOVING"
        car.t_state_start = self.t_now
        car.t_state_end = self.t_now + self.cfg.t_floor
        car.event_token += 1
        self._push_event(
            car.t_state_end, EVT_CAR_ARRIVAL, (car.car_id, car.event_token)
        )

    def _handle_car_arrival(self, car: ElevatorCar) -> None:
        car.floor += car.direction
        self.total_floors_traveled += 1

        has_alighting = any(p.dest == car.floor for p in car.passengers)
        same_call = (car.floor, car.direction)
        opp_call = (car.floor, -car.direction)
        has_same_hall = same_call in car.assigned_hall_calls
        has_ahead = car.has_stops_ahead(car.direction)
        has_turnaround_hall = (
            (opp_call in car.assigned_hall_calls)
            and (not has_ahead)
            and (car.load == 0)
        )

        # Full-car bypass check
        if not has_alighting and car.load >= self.cfg.car_capacity:
            if has_same_hall:
                car.assigned_hall_calls.discard(same_call)
                self.assigned_cars[same_call].discard(car.car_id)
                self.full_car_skips += 1
                if len(self.waiting_queues[same_call]) > 0:
                    self.pending_decisions.append((same_call, car.car_id))
            self._advance_car(car)
            return

        if has_alighting or (has_same_hall and car.load < self.cfg.car_capacity) or has_turnaround_hall:
            self._serve_floor(car)
        else:
            self._advance_car(car)

    def _serve_floor(self, car: ElevatorCar) -> None:
        f = car.floor
        t_now = self.t_now

        # 1. Alight passengers whose destination is f
        alighting = [p for p in car.passengers if p.dest == f]
        if alighting:
            # Record observable lobby arrival weight before passengers step off
            if f == 1:
                self._record_lobby_load(self.lobby_arr_loads, car.load / self.cfg.car_capacity)
            car.passengers = [p for p in car.passengers if p.dest != f]
            for pax in alighting:
                self.journey_times.append(t_now - pax.t_call)
                self._schedule_worker_next_trip(pax, t_now)

        # 2. Determine service direction under Selective Collective Control
        if car.load > 0:
            # Direction stays locked to onboard passengers
            if car.direction == 0:
                car.direction = 1 if car.passengers[0].dest > f else -1
        else:
            d = car.direction if car.direction != 0 else 1
            same_call = (f, d)
            opp_call = (f, -d)
            if car.has_stops_ahead(d) or (
                same_call in car.assigned_hall_calls and len(self.waiting_queues[same_call]) > 0
            ):
                car.direction = d
            elif opp_call in car.assigned_hall_calls and len(self.waiting_queues[opp_call]) > 0:
                car.direction = -d
            elif car.has_stops_behind(d):
                car.direction = -d
            elif len(self.waiting_queues[same_call]) > 0:
                car.direction = d
            elif len(self.waiting_queues[opp_call]) > 0:
                car.direction = -d
            else:
                car.direction = 0

        # 3. Board waiting passengers going in car.direction up to capacity C
        n_board = 0
        if car.direction != 0:
            call = (f, car.direction)
            queue = self.waiting_queues[call]
            while queue and car.load < self.cfg.car_capacity:
                pax = queue.popleft()
                self.active_waiters.discard(pax)

                a = max(self.t_last_decision, pax.t_call)
                self._boarded_cost_since_epoch += _discounted_wait_integral(
                    self.t_last_decision,
                    a,
                    t_now,
                    pax.t_call,
                    self.cfg.beta,
                    self.cfg.reward_mode,
                )
                self.wait_times.append(t_now - pax.t_call)
                self.wait_timestamps.append(pax.t_call)
                car.passengers.append(pax)
                n_board += 1

            # 4. Hall-call cancellation or overflow reassignment
            if len(queue) == 0:
                self.hall_button_lit_time.pop(call, None)
                if self.assigned_cars[call]:
                    for cid in list(self.assigned_cars[call]):
                        self.cars[cid].assigned_hall_calls.discard(call)
                    self.assigned_cars[call].clear()
            else:
                # Car filled up leaving waiters behind -> release this car's assignment
                was_assigned = call in car.assigned_hall_calls
                car.assigned_hall_calls.discard(call)
                self.assigned_cars[call].discard(car.car_id)
                if was_assigned or len(self.assigned_cars[call]) == 0:
                    self.overflow_events += 1
                    self.pending_decisions.append((call, car.car_id))

            # Record observable lobby departure weight
            if f == 1 and car.direction == 1 and n_board > 0:
                self._record_lobby_load(self.lobby_dep_loads, car.load / self.cfg.car_capacity)

        # 5. Door cycle dwell
        dwell = self.cfg.t_accel + self.cfg.t_door + self.cfg.t_pax * (len(alighting) + n_board)
        car.state = "DOORS"
        car.t_state_start = t_now
        car.t_state_end = t_now + dwell
        car.event_token += 1
        self._push_event(
            car.t_state_end, EVT_CAR_DOORS_CLOSE, (car.car_id, car.event_token)
        )

    def _handle_doors_close(self, car: ElevatorCar) -> None:
        self._advance_car(car)

    def _advance_car(self, car: ElevatorCar) -> None:
        # Check if a new call was assigned right at car.floor while doors were cycling
        for d_try in (car.direction, -car.direction) if car.direction != 0 else (1, -1):
            call = (car.floor, d_try)
            if call in car.assigned_hall_calls:
                if car.load == 0 or d_try == car.direction:
                    if car.load < self.cfg.car_capacity:
                        car.direction = d_try
                        self._serve_floor(car)
                        return
                    else:
                        car.assigned_hall_calls.discard(call)
                        self.assigned_cars[call].discard(car.car_id)
                        self.full_car_skips += 1
                        if len(self.waiting_queues[call]) > 0:
                            self.pending_decisions.append((call, car.car_id))

        # Continue in current direction if stops remain ahead
        if car.direction != 0 and car.has_stops_ahead(car.direction):
            self._start_move_one_floor(car)
            return

        # Reverse if stops exist behind
        if car.direction != 0 and car.has_stops_behind(car.direction):
            car.direction = -car.direction
            self._start_move_one_floor(car)
            return

        # If direction was 0, pick direction toward any remaining stop
        stops = car.all_stop_floors()
        if stops:
            nearest = min(stops, key=lambda fl: abs(fl - car.floor))
            if nearest != car.floor:
                car.direction = 1 if nearest > car.floor else -1
                self._start_move_one_floor(car)
                return

        car.state = "IDLE"
        car.direction = 0

    def _schedule_worker_next_trip(self, pax: PassengerTrip, t_now: float) -> None:
        w = self.workers[pax.worker_id]
        if pax.kind == "DEPART":
            self.completed_departures += 1
            return

        if pax.kind in ("ARRIVE", "RETURN_HOME"):
            # Worker just arrived back at home_floor: start work timer m_w
            idx = self.worker_meeting_idx[w.worker_id]
            if idx < len(w.meetings):
                m_w, meet_floor, m_t = w.meetings[idx]
                t_call = t_now + m_w
                if t_call < w.t_depart:
                    self.worker_meeting_idx[w.worker_id] = idx + 1
                    direction = 1 if meet_floor > w.home_floor else -1
                    nxt = PassengerTrip(
                        worker_id=w.worker_id,
                        origin=w.home_floor,
                        dest=meet_floor,
                        direction=direction,
                        t_call=t_call,
                        kind="TO_MEETING",
                        meeting_duration=m_t,
                    )
                    self._push_event(t_call, EVT_PASSENGER_CALL, nxt)
                    return

            # No more meetings before departure -> depart from home_floor to Lobby
            t_leave = max(t_now, w.t_depart)
            nxt = PassengerTrip(
                worker_id=w.worker_id,
                origin=w.home_floor,
                dest=1,
                direction=-1,
                t_call=t_leave,
                kind="DEPART",
            )
            self._push_event(t_leave, EVT_PASSENGER_CALL, nxt)
            return

        if pax.kind == "TO_MEETING":
            # Worker arrived at meeting floor -> spend m_t, then return or depart
            t_done = t_now + pax.meeting_duration
            if t_done < w.t_depart:
                direction = 1 if w.home_floor > pax.dest else -1
                nxt = PassengerTrip(
                    worker_id=w.worker_id,
                    origin=pax.dest,
                    dest=w.home_floor,
                    direction=direction,
                    t_call=t_done,
                    kind="RETURN_HOME",
                )
                self._push_event(t_done, EVT_PASSENGER_CALL, nxt)
            else:
                t_leave = max(t_now, w.t_depart)
                nxt = PassengerTrip(
                    worker_id=w.worker_id,
                    origin=pax.dest,
                    dest=1,
                    direction=-1,
                    t_call=t_leave,
                    kind="DEPART",
                )
                self._push_event(t_leave, EVT_PASSENGER_CALL, nxt)

    def _record_lobby_load(self, buf: Deque[Tuple[float, float]], load_ratio: float) -> None:
        buf.append((self.t_now, load_ratio))
        self._prune_rolling(buf)

    def _prune_rolling(self, buf: Deque[Tuple[float, float]]) -> None:
        cutoff = self.t_now - self.cfg.rolling_window_sec
        while buf and buf[0][0] < cutoff:
            buf.popleft()

    # ------------------------------------------------------------------
    # Strictly Observable State & Action Mask Construction
    # ------------------------------------------------------------------

    def _build_terminal_observation(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        obs = {
            "global": np.zeros(self.cfg.global_dim, dtype=np.float32),
            "call": np.zeros(self.cfg.call_dim, dtype=np.float32),
            "cars": np.zeros((self.cfg.num_cars, self.cfg.car_dim), dtype=np.float32),
        }
        # All-True dummy mask prevents 0 * NaN in target Q masking
        mask = np.ones(self.num_actions, dtype=bool)
        return obs, mask

    def _build_observation(self) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        if self.episode_done or self.current_call is None:
            return self._build_terminal_observation()

        cfg = self.cfg
        n = cfg.num_floors
        k = cfg.num_cars
        f_m, d_m = self.current_call
        t_now = self.t_now

        # --- A. Global context vector (dim = 8) ---
        if cfg.ablate_time:
            tau, sin_t, cos_t = 0.0, 0.0, 0.0
        else:
            tau = float(np.clip(t_now / cfg.workday_sec, -0.2, 1.2))
            sin_t = math.sin(2.0 * math.pi * tau)
            cos_t = math.cos(2.0 * math.pi * tau)

        up_lit = sum(1 for (_, d) in self.hall_button_lit_time if d == 1)
        dn_lit = sum(1 for (_, d) in self.hall_button_lit_time if d == -1)
        frac_up = up_lit / float(n - 1)
        frac_dn = dn_lit / float(n - 1)

        self._prune_rolling(self.lobby_dep_loads)
        self._prune_rolling(self.lobby_arr_loads)
        mean_dep_load = (
            sum(v for _, v in self.lobby_dep_loads) / len(self.lobby_dep_loads)
            if self.lobby_dep_loads else 0.0
        )
        mean_arr_load = (
            sum(v for _, v in self.lobby_arr_loads) / len(self.lobby_arr_loads)
            if self.lobby_arr_loads else 0.0
        )
        frac_heavy = sum(
            1 for c in self.cars if (c.load / cfg.car_capacity) >= 0.8
        ) / float(k)

        s_global = np.array(
            [tau, sin_t, cos_t, frac_up, frac_dn, mean_dep_load, mean_arr_load, frac_heavy],
            dtype=np.float32,
        )

        # --- B. Active call vector (dim = 5) ---
        t_lit = self.hall_button_lit_time.get(self.current_call, t_now)
        elapsed_norm = min(max(0.0, t_now - t_lit) / 120.0, 2.0)
        assigned_set = self.assigned_cars[self.current_call]

        s_call = np.array(
            [
                (f_m - 1.0) / (n - 1.0),
                float(d_m),
                1.0 if f_m == 1 else 0.0,
                elapsed_norm,
                len(assigned_set) / float(k),
            ],
            dtype=np.float32,
        )

        # --- C. Per-car feature matrix (k, 19) ---
        s_cars = np.zeros((k, cfg.car_dim), dtype=np.float32)
        q1, q2, q3, _ = self._zone_bounds

        for i, car in enumerate(self.cars):
            pos = car.continuous_floor(t_now, cfg.t_floor)
            pos_norm = (pos - 1.0) / (n - 1.0)
            load_ratio = car.load / float(cfg.car_capacity)

            eta, car_calls_before, marg_delay = estimate_call_metrics(
                car, self.current_call, t_now, cfg
            )

            cc_floors = car.car_call_floors
            all_stops = cc_floors | {fl for fl, _ in car.assigned_hall_calls}
            if all_stops:
                hi_stop = (max(all_stops) - 1.0) / (n - 1.0)
                lo_stop = (min(all_stops) - 1.0) / (n - 1.0)
            else:
                hi_stop = pos_norm
                lo_stop = pos_norm

            z0 = z1 = z2 = z3 = 0
            for fl in all_stops:
                if fl <= q1:
                    z0 += 1
                elif fl <= q2:
                    z1 += 1
                elif fl <= q3:
                    z2 += 1
                else:
                    z3 += 1

            signed_dist = (f_m - pos) / (n - 1.0)
            on_the_way = 1.0 if (car.direction == d_m and d_m * (f_m - pos) >= 0.0) else 0.0
            already_assigned = 1.0 if i in assigned_set else 0.0

            s_cars[i] = (
                # Kinematics & load (6)
                pos_norm,
                1.0 if car.direction == -1 else 0.0,
                1.0 if car.direction == 0 else 0.0,
                1.0 if car.direction == 1 else 0.0,
                load_ratio,
                car_calls_before / float(n),
                # Workload & queue (4)
                len(cc_floors) / float(n),
                len(car.assigned_hall_calls) / float(n),
                hi_stop,
                lo_stop,
                # Zone stop density (4)
                z0 / 6.0,
                z1 / 6.0,
                z2 / 6.0,
                z3 / 6.0,
                # Call-relative observable physics (5)
                signed_dist,
                on_the_way,
                min(eta / 120.0, 3.0),
                min(marg_delay / 120.0, 3.0),
                already_assigned,
            )

        # --- D. Valid action mask (k + 1) ---
        mask = np.zeros(self.num_actions, dtype=bool)
        for i in range(k):
            if i not in assigned_set and i != self.current_bypass_car:
                mask[i] = True
        if len(assigned_set) >= 1:
            mask[self.done_action] = True

        # Safety fallback if bypass car was the only unassigned car while 0 cars assigned
        if not mask.any():
            for i in range(k):
                if i not in assigned_set:
                    mask[i] = True
            if not mask.any():
                mask[self.done_action] = True

        obs = {"global": s_global, "call": s_call, "cars": s_cars}
        return obs, mask

    def get_metrics(self) -> Dict[str, float]:
        waits = np.asarray(self.wait_times, dtype=np.float64)
        journeys = np.asarray(self.journey_times, dtype=np.float64)
        return {
            "completed_departures": float(self.completed_departures),
            "total_trips": float(len(waits)),
            "awt": float(waits.mean()) if len(waits) else 0.0,
            "aswt": float(np.mean(waits ** 2)) if len(waits) else 0.0,
            "p95_wait": float(np.percentile(waits, 95)) if len(waits) else 0.0,
            "max_wait": float(waits.max()) if len(waits) else 0.0,
            "ajt": float(journeys.mean()) if len(journeys) else 0.0,
            "floors_traveled": float(self.total_floors_traveled),
            "full_car_skips": float(self.full_car_skips),
            "overflow_events": float(self.overflow_events),
            "decision_epochs": float(self.decision_epochs),
            "multi_car_dispatches": float(self.multi_car_dispatches),
        }