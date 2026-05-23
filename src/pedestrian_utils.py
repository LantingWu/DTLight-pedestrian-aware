import json
import math
import numpy as np


class PedestrianServiceEvent:
    """
    Internal container for a pedestrian service event.

    event_type:
        "fixed" = periodic 30s service, triggered even with zero pedestrians.
        "early" = dynamic early service, triggered only in ped_mode=aware.
    """

    def __init__(self, event_type, service_steps, service_seconds, target_dirs):
        self.event_type = event_type
        self.service_steps = int(service_steps)
        self.service_seconds = float(service_seconds)
        self.target_dirs = list(target_dirs)


class PedestrianAwareController:
    """
    Dynamic pedestrian model for DTLight experiments.

    Final Scheme:
    - ped_mode="none":
        no pedestrian arrivals and no pedestrian service.

    - ped_mode="fixed":
        pedestrians arrive by Poisson process;
        every ped_fixed_interval control steps, a fixed pedestrian service
        window is triggered, even if no pedestrians are waiting;
        fixed service duration is ped_fixed_service_seconds, default 30s.

    - ped_mode="aware":
        no fixed periodic pedestrian service is used;
        pedestrian service is triggered only by dynamic decisions when the
        pedestrian queue is large enough; early service duration is dynamic:
        10s / 20s / 30s / 40s / 50s / 60s according to queue size.

    Important:
    This controller does not let pedestrians "hitchhike" on normal vehicle phases.
    Pedestrians are served only during fixed or early pedestrian service events.
    """

    def __init__(self, var, action_dims):
        self.var = var
        self.action_dims = action_dims

        seed = int(var.get("seed", 13)) + int(var.get("ped_seed_offset", 1000))
        self.rng = np.random.RandomState(seed)

        self.mode = var.get("ped_mode", "none")
        self.arrival_rate = float(var.get("ped_arrival_rate", 0.35))
        self.step_seconds = float(var.get("ped_step_seconds", 10.0))

        self.fixed_interval = int(var.get("ped_fixed_interval", 6))
        self.fixed_service_seconds = float(var.get("ped_fixed_service_seconds", 30.0))

        self.early_min_seconds = float(var.get("ped_early_min_service_seconds", 10.0))
        self.early_max_seconds = float(var.get("ped_early_max_service_seconds", 60.0))
        self.capacity_per_10s = int(var.get("ped_capacity_per_10s", 12))

        self.min_queue_to_override = int(var.get("ped_min_queue_to_override", 12))
        self.queue_margin = int(var.get("ped_queue_margin", 6))
        # v6 direct fairness comparison:
        # early all-red is triggered when waiting pedestrians are at least
        # comparable to currently stopped/waiting vehicles.
        self.vehicle_ratio_limit = float(var.get("ped_max_vehicle_delay_ratio", 1.2))
        self.ped_vehicle_balance = float(var.get("ped_vehicle_balance", 1.0))
        self.override_cooldown = int(var.get("ped_override_cooldown", 5))

        self.reward_weight = float(var.get("ped_reward_weight", 0.01))
        self.reward_norm = float(var.get("ped_reward_norm", 10.0))

        self.reset()

    def enabled(self):
        return self.mode in ["fixed", "aware"]

    def aware(self):
        return self.mode == "aware"

    def reset(self):
        self.queues = {}
        for signal_id in self.action_dims:
            self.queues[signal_id] = {"NS": 0, "EW": 0}

        self.step_index = 0
        self.last_service_end_step = 0
        # For fixed mode, interval is measured from service START to service START.
        # Example: interval=6 and step_seconds=10 means a fixed pedestrian phase
        # starts every 60 seconds. If the service lasts 30 seconds, only the
        # remaining 30 seconds of that minute are available for normal vehicle control.
        self.last_fixed_service_start_step = 0
        self.cooldown_remaining = 0

        self.total_arrivals = 0
        self.total_served = 0
        self.total_wait_seconds = 0.0

        self.fixed_service_events = 0
        self.early_service_events = 0
        self.total_service_events = 0
        self.total_service_seconds = 0.0
        self.fixed_service_seconds_total = 0.0
        self.early_service_seconds_total = 0.0

        self.service_history = []

        self.decision_count = 0
        self.override_count = 0

    # ------------------------------------------------------------
    # Arrival and waiting
    # ------------------------------------------------------------

    def before_step(self):
        """
        Generate pedestrian arrivals for this 10-second control step.
        This should be called once before each SUMO env.step.
        """
        if not self.enabled():
            return

        for signal_id in self.queues:
            ns_arrivals = int(self.rng.poisson(self.arrival_rate))
            ew_arrivals = int(self.rng.poisson(self.arrival_rate))

            self.queues[signal_id]["NS"] += ns_arrivals
            self.queues[signal_id]["EW"] += ew_arrivals
            self.total_arrivals += ns_arrivals + ew_arrivals

    def _current_total_queue(self):
        total = 0
        for q in self.queues.values():
            total += q["NS"] + q["EW"]
        return total

    def _dominant_direction_and_queue(self):
        ns_total = 0
        ew_total = 0
        for q in self.queues.values():
            ns_total += q["NS"]
            ew_total += q["EW"]

        if ns_total >= ew_total:
            return "NS", ns_total, ew_total
        return "EW", ew_total, ns_total

    # ------------------------------------------------------------
    # Vehicle congestion proxy
    # ------------------------------------------------------------

    def _estimate_vehicle_direction_scores(self, state_dict):
        """
        Approximate vehicle congestion for NS and EW directions.

        The DTLight state vector in this project does not expose explicit
        lane-direction labels. This proxy splits the flattened nonnegative state
        vector into two halves:
            first half  -> NS proxy
            second half -> EW proxy

        This is a conservative gating heuristic only. It is not used as a
        reported vehicle-delay metric. Reported vehicle delay still comes from
        SUMO tripinfo XML.
        """
        ns_score = 0.0
        ew_score = 0.0

        for _, state_value in state_dict.items():
            try:
                arr = np.asarray(state_value, dtype=np.float32).flatten()
                arr = np.maximum(arr, 0.0)
            except Exception:
                continue

            if arr.size == 0:
                continue

            left, right = np.array_split(arr, 2)
            ns_score += float(np.sum(left))
            ew_score += float(np.sum(right))

        return {"NS": ns_score, "EW": ew_score}

    # ------------------------------------------------------------
    # Service decision and duration
    # ------------------------------------------------------------

    def _steps_from_seconds(self, seconds):
        return max(1, int(math.ceil(float(seconds) / max(self.step_seconds, 1e-6))))

    def _capacity_per_step(self):
        # The command-line parameter is explicitly per 10 seconds.
        # If ped_step_seconds is not 10, scale proportionally.
        return max(1, int(round(self.capacity_per_10s * self.step_seconds / 10.0)))

    def _fixed_service_event(self):
        steps = self._steps_from_seconds(self.fixed_service_seconds)
        return PedestrianServiceEvent(
            event_type="fixed",
            service_steps=steps,
            service_seconds=steps * self.step_seconds,
            target_dirs=["NS", "EW"],
        )

    def _early_service_event(self, target_dir, dominant_queue):
        cap = self._capacity_per_step()

        needed_steps = int(math.ceil(dominant_queue / max(cap, 1)))
        min_steps = self._steps_from_seconds(self.early_min_seconds)
        max_steps = self._steps_from_seconds(self.early_max_seconds)

        service_steps = max(min_steps, min(max_steps, needed_steps))
        return PedestrianServiceEvent(
            event_type="early",
            service_steps=service_steps,
            service_seconds=service_steps * self.step_seconds,
            target_dirs=[target_dir],
        )

    def plan_service_event(self, state_dict=None, vehicle_wait_count=None):
        """
        Decide whether a pedestrian all-red service starts at the current step.

        ped_mode=fixed:
            A fixed all-red pedestrian service is triggered by time only.
            It does not require pedestrians to be waiting.
            The duration is fixed_service_seconds, default 30s.

        ped_mode=aware:
            There is NO fixed periodic 30s service. The controller compares
            current waiting pedestrians with current waiting vehicles:

                if pedestrian_queue >= ped_vehicle_balance * vehicle_wait_count
                    trigger all-red pedestrian service

            Service duration is dynamic: 10 / 20 / 30 seconds according to
            pedestrian queue size. The all-red event serves both NS and EW
            pedestrian directions, because all vehicle movements are stopped.
        """
        if not self.enabled():
            return None

        # Fixed baseline: every N control steps, always insert a fixed 30s
        # all-red pedestrian phase, even if no pedestrians are waiting.
        if self.mode == "fixed":
            steps_since_last_fixed_start = self.step_index - self.last_fixed_service_start_step
            fixed_due = (
                self.fixed_interval > 0
                and steps_since_last_fixed_start >= self.fixed_interval
            )
            if fixed_due:
                self.last_fixed_service_start_step = self.step_index
                return self._fixed_service_event()
            return None

        # Aware controller: no fixed periodic service; only dynamic service.
        if not self.aware():
            return None

        if self.cooldown_remaining > 0:
            return None

        ped_total = self._current_total_queue()
        dominant_dir, dominant_queue, other_queue = self._dominant_direction_and_queue()

        # Basic guard: do not interrupt vehicles for tiny pedestrian queues.
        if ped_total < self.min_queue_to_override:
            return None

        # Use actual stopped/waiting vehicle count from SUMO when available.
        # Fallback to a rough state-vector proxy only if vehicle_wait_count was
        # not passed by main_offline.py.
        if vehicle_wait_count is None:
            veh = self._estimate_vehicle_direction_scores(state_dict or {})
            vehicle_wait_count = veh.get("NS", 0.0) + veh.get("EW", 0.0)

        vehicle_wait_count = max(float(vehicle_wait_count), 0.0)

        self.decision_count += 1

        # Direct fairness comparison: do not overly favor either side.
        # balance=1.0 means pedestrians and stopped vehicles have equal weight.
        if ped_total < self.ped_vehicle_balance * vehicle_wait_count:
            return None

        self.override_count += 1

        # All-red pedestrian service can serve both crossing directions.
        # Duration is based on the larger directional queue because NS and EW
        # can be discharged in parallel under the all-red abstraction.
        event = self._early_service_event(dominant_dir, dominant_queue)
        event.target_dirs = ["NS", "EW"]
        return event

    # ------------------------------------------------------------
    # Apply service and advance pedestrian time
    # ------------------------------------------------------------

    def after_step_no_service(self):
        """
        Advance one control step without pedestrian service.
        Remaining pedestrians wait for this step.
        """
        if not self.enabled():
            return {}

        remaining = self._current_total_queue()
        self.total_wait_seconds += remaining * self.step_seconds

        self.step_index += 1
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        return {signal_id: q["NS"] + q["EW"] for signal_id, q in self.queues.items()}

    def after_step_with_service(self, event):
        """
        Advance one control step inside a pedestrian all-red service event.

        Waiting-time accounting is intentionally done BEFORE discharge:
        all pedestrians currently in the queue are counted as waiting during
        this 10-second step, then up to capacity_per_step are served. This
        avoids the previous underestimation where pedestrians served in the
        same step contributed zero waiting time.
        """
        if not self.enabled() or event is None:
            return self.after_step_no_service()

        cap = self._capacity_per_step()

        # Corrected waiting-time accounting: everyone currently queued waits
        # through this service step before discharge.
        remaining_before_service = self._current_total_queue()
        self.total_wait_seconds += remaining_before_service * self.step_seconds

        for signal_id, q in self.queues.items():
            for d in event.target_dirs:
                served = min(cap, q[d])
                q[d] -= served
                self.total_served += served

        self.step_index += 1
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

        return {signal_id: q["NS"] + q["EW"] for signal_id, q in self.queues.items()}

    def complete_service_event(self, event):
        if event is None or not self.enabled():
            return

        self.total_service_events += 1
        self.total_service_seconds += event.service_seconds

        if event.event_type == "fixed":
            self.fixed_service_events += 1
            self.fixed_service_seconds_total += event.service_seconds
        elif event.event_type == "early":
            self.early_service_events += 1
            self.early_service_seconds_total += event.service_seconds
            self.cooldown_remaining = max(self.cooldown_remaining, self.override_cooldown)

        # In fixed mode, this schedules the next fixed pedestrian phase.
        # In aware mode, this value is logged only; aware mode has no periodic fixed phase.
        self.last_service_end_step = self.step_index

        self.service_history.append({
            "type": event.event_type,
            "seconds": event.service_seconds,
            "steps": event.service_steps,
            "target_dirs": list(event.target_dirs),
            "end_step": self.step_index,
        })

    # ------------------------------------------------------------
    # Reward and summary
    # ------------------------------------------------------------

    def apply_reward_penalty(self, reward_dict, ped_penalties):
        """
        Optional reward penalty for pedestrian queues.

        In this final experiment, the primary effect of pedestrian service on
        vehicles is created by advancing SUMO through the service window.
        This reward penalty is retained as a small auxiliary term.
        """
        if not self.aware():
            return reward_dict

        if self.reward_weight <= 0 or reward_dict is None:
            return reward_dict

        new_reward = dict(reward_dict)

        for signal_id, queue_size in ped_penalties.items():
            if signal_id not in new_reward:
                continue

            penalty = self.reward_weight * (queue_size / max(self.reward_norm, 1e-6))
            new_reward[signal_id] = new_reward[signal_id] - penalty

        return new_reward

    def summary(self):
        remaining = self._current_total_queue()
        avg_wait = self.total_wait_seconds / max(self.total_arrivals, 1)
        service_rate = self.total_served / max(self.total_arrivals, 1)
        override_rate = self.override_count / max(self.decision_count, 1)

        avg_service_seconds = self.total_service_seconds / max(self.total_service_events, 1)
        avg_fixed_service_seconds = self.fixed_service_seconds_total / max(self.fixed_service_events, 1)
        avg_early_service_seconds = self.early_service_seconds_total / max(self.early_service_events, 1)

        return {
            "ped_mode": self.mode,
            "ped_arrival_rate": self.arrival_rate,
            "ped_step_seconds": self.step_seconds,
            "ped_fixed_interval": self.fixed_interval,
            "ped_fixed_interval_measured_from": "service_start",
            "ped_fixed_service_seconds": self.fixed_service_seconds,
            "ped_service_blocks_vehicle_movement": True,
            "aware_has_fixed_periodic_service": False,
            "ped_vehicle_balance": float(self.ped_vehicle_balance),
            "ped_early_min_service_seconds": self.early_min_seconds,
            "ped_early_max_service_seconds": self.early_max_seconds,
            "ped_capacity_per_10s": self.capacity_per_10s,
            "total_arrivals": int(self.total_arrivals),
            "total_served": int(self.total_served),
            "remaining_queue": int(remaining),
            "total_wait_seconds": float(self.total_wait_seconds),
            "avg_ped_wait_seconds": float(avg_wait),
            "service_rate": float(service_rate),
            "fixed_service_events": int(self.fixed_service_events),
            "early_service_events": int(self.early_service_events),
            "total_service_events": int(self.total_service_events),
            "total_service_seconds": float(self.total_service_seconds),
            "avg_service_seconds": float(avg_service_seconds),
            "avg_fixed_service_seconds": float(avg_fixed_service_seconds),
            "avg_early_service_seconds": float(avg_early_service_seconds),
            "override_count": int(self.override_count),
            "decision_count": int(self.decision_count),
            "override_rate": float(override_rate),
            "service_history": self.service_history[-20:],
        }

    def summary_json(self):
        return json.dumps(self.summary(), ensure_ascii=False)
