import pickle
import json
import time
import os

import torch
import numpy as np

from dtlight.ma_dtlight import MADTLight
from global_utils.utils import set_seed_everywhere, NpEncoder
from env.multi_signal import MultiSignal
from summary.readXML import readXML
from configs.agent_config import agent_configs
from configs.map_config import map_configs
from configs.mdp_config import mdp_configs
from parser_offline import args_offline
from pedestrian_utils import PedestrianAwareController


class Experiment:
    def __init__(self, var):
        self.var = var

        self.env, obs_act = self._build_env()

        multi_offline_trajs, max_returns, state_means, state_stds = self._load_dataset(
            self.var["map"],
            self.var["data_period"],
            self.var["behavior_policy"],
            self.var["config_policy"],
        )

        self.agent = MADTLight(
            var=self.var,
            obs_act=obs_act,
            multi_offline_trajs=multi_offline_trajs,
            max_returns=max_returns,
            state_means=state_means,
            state_stds=state_stds,
        )

        action_dims = {signal_id: obs_act[signal_id][1] for signal_id in obs_act}
        self.ped_controller = PedestrianAwareController(self.var, action_dims)

        self.pretrain_iter = 0
        self.distill_iter = 0
        self.online_iter = 0

        self.logs = {
            "delay_history": {},
            "training_time": {},
            "action_refinement": {},
            "pedestrian": {},
        }

        # Legacy min-green buffers; retained for compatibility.
        self.prev_action_dict = {}
        self.phase_age = {}
        self.action_refine_stats = {
            "total_actions": 0,
            "raw_switches": 0,
            "blocked_switches": 0,
            "allowed_switches": 0,
            "kept_actions": 0,
        }

    def _build_env(self):
        mdp_config = mdp_configs.get(self.var["config_policy"])

        if mdp_config is not None:
            mdp_map_config = mdp_config.get(self.var["map"])
            if mdp_map_config is not None:
                mdp_config = mdp_map_config
            mdp_configs[self.var["config_policy"]] = mdp_config

        agt_config = agent_configs[self.var["config_policy"]]
        agt_map_config = agt_config.get(self.var["map"])

        if agt_map_config is not None:
            agt_config = agt_map_config

        if mdp_config is not None:
            agt_config["mdp"] = mdp_config

        management = agt_config["mdp"].get("management")

        if management is not None:
            supervisors = dict()
            for manager in management:
                workers = management[manager]
                for worker in workers:
                    supervisors[worker] = manager
            mdp_config["supervisors"] = supervisors

        map_config = map_configs[self.var["map"]]

        route = map_config["route"]
        if route is not None:
            route = os.path.join(self.var["pwd"], route)

        suffix = time.strftime("_%m_%d_%H_%M_%S", time.localtime(time.time()))
        run_name = "DTLight" + suffix + "-tr" + str(self.var["seed"])

        env = MultiSignal(
            run_name,
            self.var["map"],
            os.path.join(self.var["pwd"], map_config["net"]),
            agt_config["state"],
            agt_config["reward"],
            route=route,
            step_length=map_config["step_length"],
            yellow_length=map_config["yellow_length"],
            step_ratio=map_config["step_ratio"],
            end_time=map_config["end_time"],
            max_distance=agt_config["max_distance"],
            lights=map_config["lights"],
            gui=self.var["gui"],
            log_dir=self.var["log_dir"],
            libsumo=self.var["libsumo"],
            warmup=map_config["warmup"],
        )

        obs_act = dict()
        for key in env.obs_shape:
            obs_act[key] = [
                env.obs_shape[key],
                len(env.phases[key]) if key in env.phases else agt_config["management_acts"],
            ]

        return env, obs_act

    def _load_dataset(self, map_name, data_period, behavior_policy, config_policy):
        dataset_path = f"DTRL/{map_name}_{data_period}_{behavior_policy}_{config_policy}.pkl"

        with open(dataset_path, "rb") as f:
            total_trajectories = pickle.load(f)

        print(f"Loaded dataset from {dataset_path}\n")

        multi_trajectories = dict()
        max_returns = dict()
        state_means = dict()
        state_stds = dict()

        if "results" in total_trajectories:
            print(f"***** {map_name} Min Dealy: {min(total_trajectories['results'].values())} *****\n")
            total_trajectories.pop("results")

        for signal in total_trajectories:
            trajectories = total_trajectories[signal]

            states, traj_lens, returns = [], [], []

            for path in trajectories:
                states.append(path["observations"])
                traj_lens.append(len(path["observations"]))
                returns.append(path["rewards"].sum())

            traj_lens, returns = np.array(traj_lens), np.array(returns)

            states = np.concatenate(states, axis=0)
            state_mean, state_std = (
                np.mean(states, axis=0),
                np.std(states, axis=0) + 1e-6,
            )

            num_timesteps = sum(traj_lens)
            sorted_inds = np.argsort(returns)

            num_trajectories = 1
            timesteps = traj_lens[sorted_inds[-1]]
            ind = len(trajectories) - 2

            while ind >= 0 and timesteps + traj_lens[sorted_inds[ind]] < num_timesteps:
                timesteps += traj_lens[sorted_inds[ind]]
                num_trajectories += 1
                ind -= 1

            sorted_inds = sorted_inds[-num_trajectories:]
            trajectories = [trajectories[ii] for ii in sorted_inds]

            multi_trajectories[signal] = trajectories
            max_returns[signal] = np.max(returns)
            state_means[signal] = state_mean
            state_stds[signal] = state_std

        return multi_trajectories, max_returns, state_means, state_stds

    # ============================================================
    # Legacy Action Refinement / Minimum Green Shield
    # ============================================================

    def _reset_action_refiner(self):
        self.prev_action_dict = {}
        self.phase_age = {}
        self.action_refine_stats = {
            "total_actions": 0,
            "raw_switches": 0,
            "blocked_switches": 0,
            "allowed_switches": 0,
            "kept_actions": 0,
        }

    def _action_to_int(self, action):
        try:
            if torch.is_tensor(action):
                return int(action.detach().cpu().numpy().item())
            arr = np.asarray(action)
            if arr.size == 1:
                return int(arr.item())
            return int(action)
        except Exception:
            return action

    def _refine_action_min_green(self, action_dict):
        method = self.var.get("action_refine", "none")
        if method == "none":
            return action_dict
        if method != "min_green":
            raise ValueError(f"Unknown action_refine: {method}")

        min_steps = int(self.var.get("min_phase_steps", 2))
        if min_steps <= 1:
            return action_dict

        refined = {}
        for signal_id, raw_action in action_dict.items():
            raw_action_int = self._action_to_int(raw_action)
            self.action_refine_stats["total_actions"] += 1

            if signal_id not in self.prev_action_dict:
                refined[signal_id] = raw_action_int
                self.prev_action_dict[signal_id] = raw_action_int
                self.phase_age[signal_id] = 1
                self.action_refine_stats["kept_actions"] += 1
                continue

            prev_action = self.prev_action_dict[signal_id]
            age = self.phase_age.get(signal_id, 1)

            if raw_action_int != prev_action:
                self.action_refine_stats["raw_switches"] += 1
                if age < min_steps:
                    refined[signal_id] = prev_action
                    self.phase_age[signal_id] = age + 1
                    self.action_refine_stats["blocked_switches"] += 1
                else:
                    refined[signal_id] = raw_action_int
                    self.prev_action_dict[signal_id] = raw_action_int
                    self.phase_age[signal_id] = 1
                    self.action_refine_stats["allowed_switches"] += 1
            else:
                refined[signal_id] = raw_action_int
                self.phase_age[signal_id] = age + 1
                self.action_refine_stats["kept_actions"] += 1

        return refined

    # ============================================================
    # Evaluation with dynamic pedestrian service
    # ============================================================

    def _controlled_signal_ids(self):
        ids = getattr(self.env, "signal_ids", None)
        if ids is None or len(ids) == 0:
            ids = getattr(self.env, "all_ts_ids", [])
        return list(ids)

    def _capture_tls_restore_info(self):
        """
        Save the current SUMO traffic-light program and phase before forcing all-red.

        Important: traci.trafficlight.setRedYellowGreenState() can move SUMO into
        an online/custom program with a single phase. If we do not restore the
        original program, the next normal env.step(action) may crash with:
            The phase index X is not in the allowed range [0,0].
        """
        restore_info = {}
        for tls_id in self._controlled_signal_ids():
            try:
                program_id = self.env.sumo.trafficlight.getProgram(tls_id)
                phase_idx = self.env.sumo.trafficlight.getPhase(tls_id)
                state = self.env.sumo.trafficlight.getRedYellowGreenState(tls_id)
                restore_info[tls_id] = {
                    "program_id": program_id,
                    "phase_idx": int(phase_idx),
                    "state_len": len(state) if state is not None else 0,
                }
            except Exception as e:
                print(f"[WARN] Failed to capture TLS restore info for {tls_id}: {e}")
        return restore_info

    def _restore_tls_programs(self, restore_info):
        """Restore normal traffic-light programs after one all-red simulation step."""
        if not restore_info:
            return

        for tls_id, info in restore_info.items():
            try:
                program_id = info.get("program_id", None)
                phase_idx = int(info.get("phase_idx", 0))

                if program_id is not None:
                    self.env.sumo.trafficlight.setProgram(tls_id, program_id)

                # setPhase is best-effort. If SUMO already advanced program phase
                # during simulationStep, the next env.step(action) will set a valid
                # phase again. This call mainly prevents the custom one-phase online
                # program from persisting.
                try:
                    self.env.sumo.trafficlight.setPhase(tls_id, phase_idx)
                except Exception:
                    pass
            except Exception as e:
                print(f"[WARN] Failed to restore TLS program for {tls_id}: {e}")

    def _set_all_red(self, restore_info):
        """
        Force all controlled traffic lights to all-red for the next SUMO step.

        We deliberately do NOT create/replace a traffic-light program here. We use
        setRedYellowGreenState only for the temporary all-red state, then restore
        the original program immediately after the simulation step.
        """
        try:
            for tls_id in self._controlled_signal_ids():
                info = restore_info.get(tls_id, {}) if restore_info else {}
                state_len = int(info.get("state_len", 0))

                if state_len <= 0:
                    current_state = self.env.sumo.trafficlight.getRedYellowGreenState(tls_id)
                    if current_state is None:
                        continue
                    state_len = len(current_state)

                all_red_state = "r" * state_len
                self.env.sumo.trafficlight.setRedYellowGreenState(tls_id, all_red_state)
            return True
        except Exception as e:
            print(f"[WARN] Failed to set all-red pedestrian phase: {e}")
            return False

    def _estimate_waiting_vehicle_count(self):
        """
        Estimate currently waiting vehicles directly from SUMO lanes.

        We use TraCI lane.getLastStepHaltingNumber(), which counts vehicles
        with very low speed on each lane in the last simulation step. This is
        closer to the user's intended comparison: waiting pedestrians vs.
        waiting vehicles. Internal lanes are skipped when possible.
        """
        try:
            lane_ids = self.env.sumo.lane.getIDList()
        except Exception:
            return None

        total = 0.0
        for lane_id in lane_ids:
            try:
                # Skip internal junction lanes when SUMO exposes them with ':'
                if str(lane_id).startswith(":"):
                    continue
                total += float(self.env.sumo.lane.getLastStepHaltingNumber(lane_id))
            except Exception:
                continue
        return total

    def _advance_all_red_step(self):
        """
        Advance one control step under all-red signal state.

        This function mirrors MultiSignal.step() after the action-setting part:
        it advances SUMO, observes the next state, computes reward, records
        queue metrics, and checks termination. It avoids calling env.step(action)
        because env.step(action) would set a normal vehicle phase.
        """
        restore_info = self._capture_tls_restore_info()
        all_red_ok = self._set_all_red(restore_info)

        # If all-red setting fails, fall back to just advancing the simulation.
        # The warning above makes the limitation visible in the console log.
        for _ in range(self.env.step_length):
            self.env.step_sim()

        # Restore the normal traffic-light programs before returning to regular
        # DTLight env.step(action). Without this, SUMO may keep an online one-phase
        # program and later reject actions such as phase 3 with allowed range [0,0].
        self._restore_tls_programs(restore_info)

        for signal in self.env.signal_ids:
            self.env.signals[signal].observe(self.env.step_length, self.env.max_distance)

        observations = self.env.state_fn(self.env.signals)
        rewards = self.env.reward_fn(self.env.signals)

        if self.env.t == 0:
            self.env.init_queue_his(rewards)

        self.env.t += 1
        queue_lengths = self.env.calc_metrics(rewards)

        utility = {}
        for signal_id in queue_lengths:
            self.env.queue_his[signal_id].append(queue_lengths[signal_id])
            utility[signal_id] = -np.mean(self.env.queue_his[signal_id])

        done = self.env.sumo.simulation.getTime() >= self.env.end_time

        if done:
            self.env.close()
            self.env.save_utility(utility)

        info = {"eps": self.env.run, "all_red_ok": all_red_ok}
        return observations, rewards, done, info

    def evaluate(self, augment_traj=False):
        eval_start = time.time()

        if not augment_traj:
            print("Evaluating Policy.....\n")

        self.ped_controller.reset()

        if not augment_traj:
            self._reset_action_refiner()

        state_dict = self.env.reset()
        reward_dict = None
        done = False

        while not done:
            # In online data augmentation, keep the original one-action-one-step
            # DTLight trajectory structure to avoid action-memory mismatch.
            # Pedestrian service effects are applied during evaluation/deployment.
            if augment_traj:
                action_dict = self.agent.act(state_dict, augment_traj)
                state_dict, reward_dict, done, _ = self.env.step(action_dict)
                self.agent.observe(state_dict, reward_dict, done)
                continue

            # 1. Pedestrian arrivals for this 10-second control step.
            self.ped_controller.before_step()

            # 2. DTLight produces a vehicle-oriented action.
            action_dict = self.agent.act(state_dict, augment_traj)
            action_dict = self._refine_action_min_green(action_dict)

            # 3. Decide whether pedestrian service starts now.
            #    fixed mode: every 60s, all-red 30s, even with zero pedestrians.
            #    aware mode: no fixed service; dynamically inserted all-red service
            #    only when pedestrian queues justify it.
            vehicle_wait_count = self._estimate_waiting_vehicle_count()
            service_event = self.ped_controller.plan_service_event(state_dict, vehicle_wait_count=vehicle_wait_count)

            # 4. If pedestrian service is triggered, force all-red / no vehicle
            #    movement and advance SUMO for the service duration. This makes
            #    vehicle delay include pedestrian crossing time.
            if service_event is not None:
                for internal_step in range(service_event.service_steps):
                    if internal_step > 0:
                        self.ped_controller.before_step()

                    state_dict, reward_dict, done, _ = self._advance_all_red_step()
                    ped_penalties = self.ped_controller.after_step_with_service(service_event)
                    reward_dict = self.ped_controller.apply_reward_penalty(reward_dict, ped_penalties)
                    self.agent.observe(state_dict, reward_dict, done)

                    if done:
                        break

                self.ped_controller.complete_service_event(service_event)
                continue

            # 5. No pedestrian service: one normal vehicle-control step.
            state_dict, reward_dict, done, _ = self.env.step(action_dict)
            ped_penalties = self.ped_controller.after_step_no_service()
            reward_dict = self.ped_controller.apply_reward_penalty(reward_dict, ped_penalties)
            self.agent.observe(state_dict, reward_dict, done)

        if not augment_traj:
            print(f"Evaluation Time: {time.time() - eval_start:.2f}")
            print("[ACTION_REFINE_STATS]", self.action_refine_stats)

        min_delay, min_eps, current_delay, current_eps = readXML(
            log=self.var["log_dir"],
            plot=False,
            print_delay=False if augment_traj else True,
            save_result=False,
            task=[self.env.connection_name],
        )

        self.logs["delay_history"][current_eps] = current_delay
        self.logs["pedestrian"] = self.ped_controller.summary()

        if not augment_traj:
            self.logs["action_refinement"] = {
                "action_refine": self.var.get("action_refine", "none"),
                "min_phase_steps": int(self.var.get("min_phase_steps", 2)),
                "stats": self.action_refine_stats,
            }
            print("[PED_FINAL_STATS] " + self.ped_controller.summary_json())

        return current_delay, current_eps

    def pretrain(self):
        print("\n\n***************** Pretraining *****************\n\n")
        pretrain_start = time.time()
        self.agent.pretrain()
        self.logs["training_time"]["pretrain"] = time.time() - pretrain_start
        current_delay, current_eps = self.evaluate(augment_traj=False)
        return current_delay, current_eps

    def distill(self):
        print("\n\n***************** Kownledge Distillation *****************\n\n")
        distill_start = time.time()
        self.agent.distill()
        self.logs["training_time"]["distill"] = time.time() - distill_start
        current_delay, current_eps = self.evaluate(augment_traj=False)
        return current_delay, current_eps

    def online_tuning(self):
        print("\n\n***************** Online Finetuning *****************\n\n")
        online_min_delay = np.inf
        online_min_eps = 0

        while self.online_iter < self.var["max_online_iters"]:
            print("--- Augmenting Episode {} ---\n".format(self.online_iter + 1))
            self.evaluate(augment_traj=True)

            print("--- Fintuning Episode {} ---\n".format(self.online_iter + 1))
            finetuning_start = time.time()
            self.agent.finetuning(iter=self.online_iter)
            self.logs["training_time"]["finetuning_last_iter"] = time.time() - finetuning_start

            is_last_iter = self.online_iter == self.var["max_online_iters"] - 1
            if (self.online_iter + 1) % self.var["eval_interval"] == 0 or is_last_iter:
                current_delay, current_eps = self.evaluate(augment_traj=False)
                if current_delay < online_min_delay:
                    online_min_delay = current_delay
                    online_min_eps = current_eps

            self.online_iter += 1

        return online_min_delay, online_min_eps

    def save_logs(self):
        exp_setting_list = [
            "seed", "data_period", "behavior_policy", "config_policy",
            "eval_rtg_scale", "online_rtg_scale",
            "action_refine", "min_phase_steps",
            "ped_mode", "ped_arrival_rate", "ped_step_seconds",
            "ped_fixed_interval", "ped_fixed_service_seconds",
            "ped_early_min_service_seconds", "ped_early_max_service_seconds",
            "ped_capacity_per_10s", "ped_min_queue_to_override",
            "ped_queue_margin", "ped_max_vehicle_delay_ratio",
            "ped_override_cooldown", "ped_reward_weight", "ped_reward_norm",
        ]
        struct_list = ["transformer_model", "adapter", "n_layer", "n_head", "embed_dim"]

        self.logs["exp_setting"] = {}
        self.logs["model_structure"] = {}

        for setting in exp_setting_list:
            if setting in self.var:
                self.logs["exp_setting"][setting] = self.var[setting]

        for struct in struct_list:
            self.logs["model_structure"][struct] = self.var[struct]

        log_dir = os.path.join(self.var["save_dir"], "exp_logs")
        os.makedirs(log_dir, exist_ok=True)
        file_path = f"{log_dir}/{self.var['map']}_logs.json"

        with open(file_path, "a") as f:
            json.dump(self.logs, f, cls=NpEncoder, indent=4)

        print(f"Saved logs to {file_path}\n")

    def __call__(self):
        print(self.var)
        set_seed_everywhere(self.var["seed"])

        teacher_min_delay, _ = self.pretrain()

        student_min_delay = 0
        online_min_delay = 0
        online_min_eps = 0

        if self.var["max_distill_iters"]:
            student_min_delay, _ = self.distill()

        if self.var["max_online_iters"]:
            online_min_delay, online_min_eps = self.online_tuning()

        print("\n=*=*=*=*=*=*=* END EXPERIMENT =*=*=*=*=*=*=*=\n")
        return teacher_min_delay, student_min_delay, online_min_delay, online_min_eps, self.logs


if __name__ == "__main__":
    args = args_offline()
    args.libsumo = True
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    experiment = Experiment(vars(args))
    experiment()
