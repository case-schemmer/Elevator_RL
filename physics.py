from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

from config import SimConfig

HallCall = Tuple[int, int]  # (floor, direction in {-1, +1})


@dataclass(eq=False)
class PassengerTrip:
    worker_id: int
    origin: int
    dest: int
    direction: int
    t_call: float
    kind: str  # "ARRIVE", "TO_MEETING", "RETURN_HOME", "DEPART"
    meeting_duration: float = 0.0


@dataclass
class ElevatorCar:
    car_id: int
    floor: int = 1
    direction: int = 0          # -1 (down), 0 (idle), +1 (up)
    state: str = "IDLE"         # "IDLE", "MOVING", "DOORS"
    t_state_start: float = 0.0
    t_state_end: float = 0.0
    event_token: int = 0        # invalidates stale heap events cleanly
    passengers: List[PassengerTrip] = field(default_factory=list)
    assigned_hall_calls: Set[HallCall] = field(default_factory=set)

    @property
    def load(self) -> int:
        return len(self.passengers)

    @property
    def car_call_floors(self) -> Set[int]:
        """Observable lit destination buttons inside the cab."""
        return {p.dest for p in self.passengers}

    def continuous_floor(self, t_now: float, t_floor: float) -> float:
        if self.state != "MOVING" or self.direction == 0:
            return float(self.floor)
        frac = (t_now - self.t_state_start) / t_floor
        frac = 0.0 if frac < 0.0 else (1.0 if frac > 1.0 else frac)
        return float(self.floor) + self.direction * frac

    def all_stop_floors(self) -> Set[int]:
        stops = self.car_call_floors
        for f, _ in self.assigned_hall_calls:
            stops.add(f)
        return stops

    def has_stops_ahead(self, direction: int) -> bool:
        if direction == 1:
            for p in self.passengers:
                if p.dest > self.floor:
                    return True
            for f, _ in self.assigned_hall_calls:
                if f > self.floor:
                    return True
            return False
        if direction == -1:
            for p in self.passengers:
                if p.dest < self.floor:
                    return True
            for f, _ in self.assigned_hall_calls:
                if f < self.floor:
                    return True
            return False
        return False

    def has_stops_behind(self, direction: int) -> bool:
        return self.has_stops_ahead(-direction)


def _simulate_scan_schedule(
    start_floor: int,
    start_dir: int,
    base_delay: float,
    car_calls: Set[int],
    hall_calls: Set[HallCall],
    cfg: SimConfig,
) -> Tuple[Dict[int, float], Dict[HallCall, float]]:
    """
    Fast deterministic Selective Collective Control (SCAN) estimator using ONLY
    observable cab buttons and assigned hall calls.

    Returns:
      car_arrival_times:  floor -> estimated arrival time (s from t_now)
      hall_arrival_times: (floor, dir) -> estimated arrival time (s from t_now)
    """
    rem_car = set(car_calls)
    rem_hall = set(hall_calls)
    car_times: Dict[int, float] = {}
    hall_times: Dict[HallCall, float] = {}

    if not rem_car and not rem_hall:
        return car_times, hall_times

    stop_dwell = cfg.t_accel + cfg.t_door + cfg.nominal_pax_per_stop * cfg.t_pax
    cur_f = start_floor
    cur_t = base_delay
    d = start_dir

    if d == 0:
        # Pick initial direction toward nearest/first stop
        all_f = rem_car | {f for f, _ in rem_hall}
        nearest_f = min(all_f, key=lambda x: abs(x - cur_f))
        if nearest_f > cur_f:
            d = 1
        elif nearest_f < cur_f:
            d = -1
        else:
            # Already at the target floor
            d = next((hd for hf, hd in rem_hall if hf == cur_f), 1)

    # At most 3 sweeps cover any SCAN route
    for _ in range(3):
        if not rem_car and not rem_hall:
            break

        # 1. Floors served along direction d
        if d == 1:
            same_dir_floors = sorted(
                {f for f in rem_car if f >= cur_f}
                | {f for f, hd in rem_hall if f >= cur_f and hd == 1}
            )
            opp_ahead = [f for f, hd in rem_hall if f >= cur_f and hd == -1]
            turnaround = max(opp_ahead) if opp_ahead else None
        else:
            same_dir_floors = sorted(
                {f for f in rem_car if f <= cur_f}
                | {f for f, hd in rem_hall if f <= cur_f and hd == -1},
                reverse=True,
            )
            opp_ahead = [f for f, hd in rem_hall if f <= cur_f and hd == 1]
            turnaround = min(opp_ahead) if opp_ahead else None

        for f in same_dir_floors:
            cur_t += abs(f - cur_f) * cfg.t_floor
            cur_f = f
            if f in rem_car:
                car_times[f] = cur_t
                rem_car.remove(f)
            if (f, d) in rem_hall:
                hall_times[(f, d)] = cur_t
                rem_hall.remove((f, d))
            cur_t += stop_dwell

        # If an opposite-direction hall call lies strictly beyond the last stop,
        # travel to that farthest floor before reversing.
        if turnaround is not None and (
            (d == 1 and turnaround > cur_f) or (d == -1 and turnaround < cur_f)
        ):
            cur_t += abs(turnaround - cur_f) * cfg.t_floor
            cur_f = turnaround

        d = -d

    return car_times, hall_times


def estimate_call_metrics(
    car: ElevatorCar,
    call: HallCall,
    t_now: float,
    cfg: SimConfig,
) -> Tuple[float, int, float]:
    """
    Strictly observable physics features for assigning `call` to `car`:
      - eta: estimated pickup time (seconds)
      - car_calls_before: number of lit onboard car buttons reached before `call`
      - marginal_delay: observable delay proxy imposed on existing stops (seconds)
    """
    if car.state == "MOVING":
        start_floor = car.floor + car.direction
        base_delay = max(0.0, car.t_state_end - t_now)
    elif car.state == "DOORS":
        start_floor = car.floor
        base_delay = max(0.0, car.t_state_end - t_now)
    else:
        start_floor = car.floor
        base_delay = 0.0

    car_calls = car.car_call_floors
    hall_calls = car.assigned_hall_calls

    # Exact fast-path: empty car with no queued calls
    if not car_calls and not hall_calls:
        eta = base_delay + abs(call[0] - start_floor) * cfg.t_floor
        return eta, 0, 0.0

    base_car_t, base_hall_t = _simulate_scan_schedule(
        start_floor, car.direction, base_delay, car_calls, hall_calls, cfg
    )

    if call in hall_calls:
        eta = base_hall_t.get(call, base_delay)
        car_calls_before = sum(1 for t in base_car_t.values() if t <= eta)
        return eta, car_calls_before, 0.0

    with_hall = hall_calls | {call}
    new_car_t, new_hall_t = _simulate_scan_schedule(
        start_floor, car.direction, base_delay, car_calls, with_hall, cfg
    )

    eta = new_hall_t.get(call, base_delay + cfg.num_floors * cfg.t_floor)
    car_calls_before = sum(1 for t in new_car_t.values() if t <= eta)

    # Observable marginal delay: extra wait imposed on existing onboard buttons
    # (weighted by cab weight ratio) plus existing assigned hall calls.
    load_ratio = car.load / cfg.car_capacity
    extra_car = sum(max(0.0, new_car_t[f] - base_car_t[f]) for f in base_car_t)
    extra_hall = sum(max(0.0, new_hall_t[hc] - base_hall_t[hc]) for hc in base_hall_t)
    marginal_delay = extra_car * load_ratio + extra_hall

    return eta, car_calls_before, marginal_delay