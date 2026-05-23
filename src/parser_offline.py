import argparse
import pathlib
import os


def args_offline():
    parser = argparse.ArgumentParser()

    parser.add_argument("--map", type=str, default="cologne1",
                        choices=['ingolstadt1', 'cologne1',
                                 'cologne3', 'cologne8',
                                 'grid4x4', 'arterial4x4',
                                 '3lane', 'arterial1', '2lane'])
    parser.add_argument("--data_period", type=str, default="100-hour",
                        help='period of offline data collection')
    parser.add_argument("--behavior_policy", type=str, default='IDQN',
                        help='behavior policy used in offline data collection')
    parser.add_argument("--config_policy", type=str, default='MA2C',
                        help='policy used for env configuration (state, reward)')
    parser.add_argument("--seed", type=int, default=13)

    # =========================
    # Model options
    # =========================
    parser.add_argument("--load_model", type=str, default=None,
                        choices=['pretrain', 'teacher', 'distill', 'finetune'])
    parser.add_argument("--max_seq_len", type=int, default=20,
                        help='max sequence/context length of subtrajectories in training')
    parser.add_argument("--eval_context_length", type=int, default=15)
    parser.add_argument("--ordering", type=int, default=0)
    parser.add_argument("--stochastic_policy", type=bool, default=True)
    parser.add_argument("--embed_dim", type=int, default=256,
                        help='n_embd: dimensionality of the embeddings and hidden states')
    parser.add_argument("--n_layer", type=int, default=2)
    parser.add_argument("--n_head", type=int, default=2)
    parser.add_argument("--activation_function", type=str, default="relu")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--transformer_model", type=str, default="gpt2",
                        choices=['gpt2', 'distilbert', 'trajgpt2'])
    parser.add_argument("--adapter", type=str, default='compacter++',
                        choices=['pfeiffer', 'houlsby', 'parallel',
                                 'pfeiffer_inv', 'houlsby_inv',
                                 'compacter', 'compacter++', 'prefix_tuning',
                                 'lora', 'ia3', 'mam', 'unipelt'])

    # =========================
    # Evaluation options
    # =========================
    parser.add_argument("--eval_rtg_scale", type=float, default=0.2,
                        help='target RTG scale used in evaluation')
    parser.add_argument("--num_eval_episodes", type=int, default=1)

    # =========================
    # Shared training options
    # =========================
    parser.add_argument("--reward_scale", type=float, default=1)
    parser.add_argument("--init_temperature", type=float, default=0.1,
                        help='weight of exploration entropy in DT loss function')
    parser.add_argument("--batch_size", type=int, default=256,
                        help='number of sampled trajectories/subtrajectories')
    parser.add_argument("--learning_rate", "-lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", "-wd", type=float, default=5e-4)
    parser.add_argument("--warmup_steps", type=int, default=10000)

    # =========================
    # Pretraining options
    # =========================
    parser.add_argument("--max_pretrain_iters", type=int, default=1)
    parser.add_argument("--num_updates_per_pretrain_iter", type=int, default=2000,
                        help='total sampled training data = updates * batch_size')

    # =========================
    # Distillation options
    # =========================
    parser.add_argument("--max_distill_iters", type=int, default=1)
    parser.add_argument("--num_updates_per_distill_iter", type=int, default=3000)
    parser.add_argument("--softmax_temperature", default=8, type=float,
                        help="Temperature for the softmax temperature.")
    parser.add_argument("--alpha_ce", default=0.4, type=float,
                        help="Linear weight for the distillation loss. Must be >=0.")
    parser.add_argument("--alpha_dt", default=1, type=float,
                        help="Linear weight of the DecisionTransformer loss. Must be >=0.")
    parser.add_argument("--alpha_cos", default=0.0, type=float,
                        help="Linear weight of the cosine embedding loss. Must be >=0.")

    # =========================
    # Online fine-tuning options
    # =========================
    parser.add_argument("--max_online_iters", type=int, default=10)
    parser.add_argument("--num_updates_per_online_iter", type=int, default=300)
    parser.add_argument("--online_rtg_scale", type=float, default=0.3,
                        help='target RTG scale used in online fine-tuning')
    parser.add_argument("--eval_interval", type=int, default=1)
    parser.add_argument("--replay_size", type=int, default=100,
                        help='number of trajectories in replay buffer')

    # =========================
    # Environment options
    # =========================
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--libsumo", type=bool, default=True,
                        help='True when in Linux system')
    parser.add_argument("--gui", action='store_true', default=False)
    parser.add_argument("--max_episode_length", type=int, default=360)
    parser.add_argument("--log_to_tb", "-w", type=bool, default=True)
    parser.add_argument("--save_dir", type=str, default="./exp/")
    parser.add_argument("--exp_name", type=str, default="default")
    parser.add_argument("--pwd", type=str, default=str(pathlib.Path().absolute()) + os.sep)
    parser.add_argument("--log_dir", type=str, default='logs/')
    parser.add_argument("--data_dir", type=str,
                        default=str(pathlib.Path().absolute()) + os.sep + 'DTRL' + os.sep)
    parser.add_argument("--res_dir", type=str,
                        default=str(pathlib.Path().absolute()) + os.sep + 'results' + os.sep)

    # =========================
    # Compatibility options from previous experiments
    # =========================
    parser.add_argument("--obs_delay", type=int, default=0,
                        help="Number of control steps of observation delay. 0 means no delay.")
    parser.add_argument("--obs_noise_std", type=float, default=0.0,
                        help="Gaussian noise std added to observed states. 0 means no noise.")
    parser.add_argument("--robust_filter", type=str, default="none",
                        choices=["none", "ema", "linear"],
                        help="State recovery method under delayed/noisy observations.")
    parser.add_argument("--ema_alpha", type=float, default=0.6,
                        help="EMA smoothing coefficient for robust_filter=ema.")
    parser.add_argument("--action_refine", type=str, default="none",
                        choices=["none", "min_green"],
                        help="Legacy rule-based action refinement.")
    parser.add_argument("--min_phase_steps", type=int, default=2,
                        help="Minimum number of decision steps before allowing a phase switch.")

    # =========================
    # Dynamic Pedestrian Service options
    # =========================
    parser.add_argument("--ped_mode", type=str, default="none",
                        choices=["none", "fixed", "aware"],
                        help="none: no pedestrian model; "
                             "fixed: fixed all-red pedestrian service every N steps; "
                             "aware: dynamic all-red pedestrian service only, with no fixed periodic service.")
    parser.add_argument("--ped_arrival_rate", type=float, default=0.35,
                        help="Poisson arrival rate per crossing direction per control step.")
    parser.add_argument("--ped_step_seconds", type=float, default=10.0,
                        help="Seconds represented by one signal control step.")

    # Fixed service: every 60 seconds by default, always lasts 30 seconds,
    # even when no pedestrians are waiting.
    parser.add_argument("--ped_fixed_interval", type=int, default=6,
                        help="Fixed pedestrian service interval in control steps. "
                             "With ped_step_seconds=10 and interval=6, this is 60s.")
    parser.add_argument("--ped_fixed_service_seconds", type=float, default=30.0,
                        help="Duration of each fixed pedestrian service window in seconds. "
                             "This is applied only in ped_mode=fixed.")

    # Early service: only in ped_mode=aware, duration is dynamic in 10s intervals.
    # Default allows 10/20/30/40/50/60 seconds when the queue is large enough.
    parser.add_argument("--ped_early_min_service_seconds", type=float, default=10.0,
                        help="Minimum duration of dynamic early pedestrian service.")
    parser.add_argument("--ped_early_max_service_seconds", type=float, default=60.0,
                        help="Maximum duration of dynamic early pedestrian service. "
                             "Default 60s allows 10/20/30/40/50/60s service windows.")

    parser.add_argument("--ped_capacity_per_10s", type=int, default=12,
                        help="Pedestrians served per direction per 10 seconds.")
    parser.add_argument("--ped_min_queue_to_override", type=int, default=12,
                        help="Minimum dominant pedestrian queue required to trigger early service.")
    parser.add_argument("--ped_queue_margin", type=int, default=6,
                        help="Required queue difference between dominant and other direction.")
    parser.add_argument("--ped_max_vehicle_delay_ratio", type=float, default=1.2,
                        help="Legacy conservative vehicle gate retained for compatibility.")
    parser.add_argument("--ped_vehicle_balance", type=float, default=1.0,
                        help="Aware-mode direct fairness ratio. Service pedestrians when waiting_pedestrians >= ped_vehicle_balance * waiting_vehicles. 1.0 means equal priority.")
    parser.add_argument("--ped_override_cooldown", type=int, default=5,
                        help="Minimum number of control steps between early pedestrian services.")

    # Reward penalty is retained for compatibility, but the main reported metrics
    # are vehicle delay from SUMO and pedestrian waiting from the pedestrian model.
    parser.add_argument("--ped_reward_weight", type=float, default=0.01,
                        help="Penalty weight of pedestrian queue added to reward.")
    parser.add_argument("--ped_reward_norm", type=float, default=10.0,
                        help="Normalization factor for pedestrian reward penalty.")
    parser.add_argument("--ped_seed_offset", type=int, default=1000,
                        help="Random seed offset for pedestrian Poisson arrivals.")

    args = parser.parse_args()

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.res_dir, exist_ok=True)

    return args
