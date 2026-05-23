import os
import sys
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "src"))

from parser_offline import args_offline
from main_offline import Experiment


if __name__ == "__main__":
    args = args_offline()

    # Windows: use TraCI instead of libsumo
    args.libsumo = False

    # Device
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 80)
    print("DTLight Windows Runner")
    print(f"Device: {args.device}")
    print(f"Map: {args.map}")
    print(f"Behavior policy: {args.behavior_policy}")
    print(f"Config policy: {args.config_policy}")
    print(f"libsumo: {args.libsumo}")
    print(f"save_dir: {args.save_dir}")
    print(f"log_dir: {args.log_dir}")
    print("=" * 80)

    experiment = Experiment(vars(args))

    result = experiment()

    print("\nRAW_RESULT")
    print(type(result))
    print(result)

    if isinstance(result, tuple) and len(result) >= 4:
        teacher_min_delay = result[0]
        student_min_delay = result[1]
        online_min_delay = result[2]
        online_min_eps = result[3]
    else:
        teacher_min_delay = 0
        student_min_delay = 0
        online_min_delay = 0
        online_min_eps = 0

    try:
        experiment.save_logs()
    except Exception as e:
        print(f"[WARN] save_logs failed: {e}")

    print("\nFINAL_RESULT")
    print("teacher_min_delay, student_min_delay, online_min_delay, online_min_eps:")
    print((teacher_min_delay, student_min_delay, online_min_delay, online_min_eps))