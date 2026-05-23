# visualize_dtlight_results.py
# 用途：
# 1. 自动从 runs/*/console.log 提取 FINAL_RESULT
# 2. 生成 runs/results_summary.csv
# 3. 生成 DTLight 课程 project 所需的可视化图
#
# 运行：
# python visualize_dtlight_results.py --rebuild
# python visualize_dtlight_results.py

from pathlib import Path
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_run_name(run_name: str):
    """
    解析你的实验文件夹名，例如：
    EXP3_2lane_IDQN_seed13_online5
    EXP4_cologne1_IDQN_seed13_online0
    EXP2_2lane_EMP_seed13_online0
    """
    tokens = run_name.split("_")

    experiment = tokens[0] if tokens else "UNKNOWN"

    behavior_candidates = {"IDQN", "EMP", "MAXPRESSURE", "MAXPRESSURE2", "MAX_PRESSURE"}
    behavior_idx = None
    for i, t in enumerate(tokens):
        if t.upper() in behavior_candidates:
            behavior_idx = i
            break

    if behavior_idx is None:
        # 解析失败时给默认值
        return {
            "experiment": experiment,
            "map": "unknown",
            "behavior_policy": "unknown",
            "seed": np.nan,
            "online_iters": np.nan,
        }

    map_name = "_".join(tokens[1:behavior_idx])
    behavior = tokens[behavior_idx]

    seed = np.nan
    online_iters = np.nan

    for t in tokens:
        if t.startswith("seed"):
            try:
                seed = int(t.replace("seed", ""))
            except ValueError:
                pass

        if t.startswith("online"):
            try:
                online_iters = int(t.replace("online", ""))
            except ValueError:
                pass

        obs_delay = 0
    obs_noise_std = 0.0
    robust_filter = "none"

    for t in tokens:
        if t.startswith("delay"):
            try:
                obs_delay = int(t.replace("delay", ""))
            except ValueError:
                pass

        if t.startswith("noise"):
            raw = t.replace("noise", "")
            try:
                # noise005 -> 0.05, noise001 -> 0.01
                if raw.startswith("0") and len(raw) > 1:
                    obs_noise_std = float("0." + raw[1:])
                else:
                    obs_noise_std = float(raw)
            except ValueError:
                pass

        if t in ["none", "ema", "linear"]:
            robust_filter = t

    return {
        "experiment": experiment,
        "map": map_name,
        "behavior_policy": behavior,
        "seed": seed,
        "online_iters": online_iters,
        "obs_delay": obs_delay,
        "obs_noise_std": obs_noise_std,
        "robust_filter": robust_filter,
    }

def read_text_auto(path: Path):
    """
    自动兼容 PowerShell Tee-Object 的 UTF-16 日志，以及 UTF-8/GBK 日志。
    """
    raw = path.read_bytes()

    for enc in ["utf-8-sig", "utf-16", "utf-16-le", "gbk", "latin1"]:
        try:
            text = raw.decode(enc)
            if "FINAL_RESULT" in text or "teacher_min_delay" in text:
                return text
        except Exception:
            continue

    return raw.decode("utf-8", errors="ignore")


def extract_numbers(s: str):
    """
    从一行文本里提取数字，兼容：
    (12.3, 13.2, 11.9, 2)
    [12.3, 13.2, 11.9, 2]
    np.float64(12.3)
    tensor(12.3)
    """
    s = re.sub(r"np\.float\d+\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\)", r"\1", s)
    s = re.sub(r"tensor\(([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?).*?\)", r"\1", s)
    return [float(x) for x in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", s)]


def parse_final_result(console_log: Path):
    """
    从 console.log 里提取：
    teacher_min_delay, student_min_delay, online_min_delay, online_min_eps
    """
    text = read_text_auto(console_log)

    lines = text.splitlines()
    final_indices = [i for i, line in enumerate(lines) if "FINAL_RESULT" in line]

    if not final_indices:
        return None

    start = final_indices[-1]

    # 优先找 FINAL_RESULT 后面带括号或方括号的结果行
    candidate_lines = lines[start:start + 30]

    for line in candidate_lines:
        stripped = line.strip()

        # 跳过标题行
        if "teacher_min_delay" in stripped:
            continue

        # 只优先解析真正像结果 tuple/list 的行
        if stripped.startswith("(") or stripped.startswith("["):
            nums = extract_numbers(stripped)
            if len(nums) >= 4:
                vals = nums[:4]
                return {
                    "teacher_delay": vals[0],
                    "student_delay": vals[1],
                    "online_delay": vals[2],
                    "online_best_episode": vals[3],
                }

    # 兜底：在 FINAL_RESULT 后面整段里找最后一个 tuple/list
    chunk = "\n".join(candidate_lines)
    matches = re.findall(r"[\(\[]([^\)\]]+)[\)\]]", chunk, flags=re.S)

    for m in reversed(matches):
        nums = extract_numbers(m)
        if len(nums) >= 4:
            vals = nums[:4]
            return {
                "teacher_delay": vals[0],
                "student_delay": vals[1],
                "online_delay": vals[2],
                "online_best_episode": vals[3],
            }

    print(f"[WARN] FINAL_RESULT found but cannot parse 4 numbers: {console_log}")
    print("\n".join(candidate_lines[:15]))
    return None


def rebuild_summary(runs_dir: Path, output_csv: Path):
    rows = []

    for log_path in sorted(runs_dir.glob("*/console.log")):
        run_name = log_path.parent.name
        meta = parse_run_name(run_name)
        result = parse_final_result(log_path)

        if result is None:
            print(f"[SKIP] No FINAL_RESULT found: {log_path}")
            continue

        row = {
            "experiment": run_name,
            "map": meta["map"],
            "behavior_policy": meta["behavior_policy"],
            "seed": meta["seed"],
            "online_iters": meta["online_iters"],
            "obs_delay": meta.get("obs_delay", 0),
            "obs_noise_std": meta.get("obs_noise_std", 0.0),
            "robust_filter": meta.get("robust_filter", "none"),
            "teacher_delay": result["teacher_delay"],
            "student_delay": result["student_delay"],
            "online_delay": result["online_delay"],
            "online_best_episode": result["online_best_episode"],
            "save_dir": f"exp/{run_name}",
            "log_dir": f"logs/{run_name}",
            "console_log": str(log_path).replace("\\", "/"),
        }
        rows.append(row)

    if not rows:
        print("[WARN] No valid logs found.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False, encoding="utf-8-sig")

    print(f"[OK] Summary saved to: {output_csv}")
    print(df)
    return df


def load_summary(csv_path: Path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find {csv_path}. Run with --rebuild first.")

    df = pd.read_csv(csv_path)

    numeric_cols = [
        "seed",
        "online_iters",
        "teacher_delay",
        "student_delay",
        "online_delay",
        "online_best_episode",
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def effective_delay(row):
    """
    online_iters = 0 时，没有 online fine-tuning，
    所以应该用 student_delay，而不是 online_delay。
    """
    online_iters = row.get("online_iters", np.nan)
    online_delay = row.get("online_delay", np.nan)

    if pd.isna(online_iters) or online_iters <= 0:
        return row["student_delay"]

    if pd.isna(online_delay) or online_delay <= 0:
        return row["student_delay"]

    return online_delay


def save_plot(fig_path: Path):
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[FIG] Saved: {fig_path}")


def plot_stage_comparison(df: pd.DataFrame, out_dir: Path, target_map="2lane", behavior="IDQN"):
    """
    Fig 1: DTLight-t / DTLight-s / DTLight-o 对比
    选择指定 map + behavior 下 online_iters 最大的一条结果。
    """
    sub = df[(df["map"] == target_map) & (df["behavior_policy"] == behavior)].copy()

    if sub.empty:
        print(f"[SKIP] Fig1: no data for {target_map}, {behavior}")
        return

    sub = sub.sort_values("online_iters")
    row = sub.iloc[-1]

    labels = ["DTLight-t", "DTLight-s"]
    values = [row["teacher_delay"], row["student_delay"]]

    if row["online_iters"] > 0 and row["online_delay"] > 0:
        labels.append("DTLight-o")
        values.append(row["online_delay"])

    plt.figure(figsize=(7, 5))
    plt.bar(labels, values)
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"DTLight Stage Comparison ({target_map}, {behavior})")

    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")

    save_plot(out_dir / "fig1_stage_comparison.png")


def plot_online_episode_curve(df: pd.DataFrame, out_dir: Path, target_map="2lane", behavior="IDQN"):
    """
    Fig 2: online fine-tuning episodes vs average delay
    online_iters=0 用 student_delay；
    online_iters>0 用 online_delay。
    """
    sub = df[(df["map"] == target_map) & (df["behavior_policy"] == behavior)].copy()

    if sub.empty:
        print(f"[SKIP] Fig2: no data for {target_map}, {behavior}")
        return

    sub["plot_delay"] = sub.apply(effective_delay, axis=1)

    grouped = (
        sub.groupby("online_iters", as_index=False)
        .agg(mean_delay=("plot_delay", "mean"), std_delay=("plot_delay", "std"))
        .sort_values("online_iters")
    )

    plt.figure(figsize=(8, 5))

    if grouped["std_delay"].notna().sum() > 0:
        plt.errorbar(
            grouped["online_iters"],
            grouped["mean_delay"],
            yerr=grouped["std_delay"].fillna(0),
            marker="o",
            capsize=4,
        )
    else:
        plt.plot(grouped["online_iters"], grouped["mean_delay"], marker="o")

    plt.xlabel("Online Fine-tuning Episodes")
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"Effect of Online Fine-tuning ({target_map}, {behavior})")
    plt.grid(True, alpha=0.3)

    for _, r in grouped.iterrows():
        plt.text(r["online_iters"], r["mean_delay"], f"{r['mean_delay']:.2f}", ha="center", va="bottom")

    save_plot(out_dir / "fig2_online_finetuning_curve.png")


def plot_behavior_policy_comparison(df: pd.DataFrame, out_dir: Path, target_map="2lane", online_iters=0):
    """
    Fig 3: IDQN vs EMP / MAXPRESSURE offline dataset 对比
    默认比较 online_iters=0，也就是只看 teacher/student。
    """
    sub = df[(df["map"] == target_map) & (df["online_iters"] == online_iters)].copy()

    if sub.empty:
        print(f"[SKIP] Fig3: no data for {target_map}, online_iters={online_iters}")
        return

    grouped = (
        sub.groupby("behavior_policy", as_index=False)
        .agg(
            teacher_delay=("teacher_delay", "mean"),
            student_delay=("student_delay", "mean"),
            online_delay=("online_delay", "mean"),
        )
        .sort_values("behavior_policy")
    )

    behaviors = grouped["behavior_policy"].tolist()
    x = np.arange(len(behaviors))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, grouped["teacher_delay"], width, label="DTLight-t")
    plt.bar(x + width / 2, grouped["student_delay"], width, label="DTLight-s")

    plt.xticks(x, behaviors)
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"Effect of Offline Dataset Quality ({target_map})")
    plt.legend()

    for i, v in enumerate(grouped["teacher_delay"]):
        plt.text(i - width / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    for i, v in enumerate(grouped["student_delay"]):
        plt.text(i + width / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    save_plot(out_dir / "fig3_behavior_policy_comparison.png")


def plot_scenario_comparison(df: pd.DataFrame, out_dir: Path, behavior="IDQN", online_iters=0):
    """
    Fig 4: 不同 traffic scenario 对比。
    默认比较 online_iters=0，即 teacher/student。
    """
    sub = df[(df["behavior_policy"] == behavior) & (df["online_iters"] == online_iters)].copy()

    if sub.empty:
        print(f"[SKIP] Fig4: no data for behavior={behavior}, online_iters={online_iters}")
        return

    grouped = (
        sub.groupby("map", as_index=False)
        .agg(
            teacher_delay=("teacher_delay", "mean"),
            student_delay=("student_delay", "mean"),
            online_delay=("online_delay", "mean"),
        )
        .sort_values("map")
    )

    maps = grouped["map"].tolist()
    x = np.arange(len(maps))
    width = 0.35

    plt.figure(figsize=(9, 5))
    plt.bar(x - width / 2, grouped["teacher_delay"], width, label="DTLight-t")
    plt.bar(x + width / 2, grouped["student_delay"], width, label="DTLight-s")

    plt.xticks(x, maps)
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"Scenario-wise Performance Comparison ({behavior}, online={online_iters})")
    plt.legend()

    for i, v in enumerate(grouped["teacher_delay"]):
        plt.text(i - width / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    for i, v in enumerate(grouped["student_delay"]):
        plt.text(i + width / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)

    save_plot(out_dir / "fig4_scenario_comparison.png")


def plot_scenario_comparison_with_online(df: pd.DataFrame, out_dir: Path, behavior="IDQN", online_iters=3):
    """
    Fig 4 enhanced: 如果你跑了 online_iters=3，
    画 teacher/student/online 三组柱状图。
    """
    sub = df[(df["behavior_policy"] == behavior) & (df["online_iters"] == online_iters)].copy()

    if sub.empty:
        print(f"[SKIP] Fig4 enhanced: no data for behavior={behavior}, online_iters={online_iters}")
        return

    sub = sub[sub["online_delay"] > 0]

    if sub.empty:
        print(f"[SKIP] Fig4 enhanced: online_delay invalid.")
        return

    grouped = (
        sub.groupby("map", as_index=False)
        .agg(
            teacher_delay=("teacher_delay", "mean"),
            student_delay=("student_delay", "mean"),
            online_delay=("online_delay", "mean"),
        )
        .sort_values("map")
    )

    maps = grouped["map"].tolist()
    x = np.arange(len(maps))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - width, grouped["teacher_delay"], width, label="DTLight-t")
    plt.bar(x, grouped["student_delay"], width, label="DTLight-s")
    plt.bar(x + width, grouped["online_delay"], width, label="DTLight-o")

    plt.xticks(x, maps)
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"Scenario-wise Performance with Online Fine-tuning ({behavior}, online={online_iters})")
    plt.legend()

    save_plot(out_dir / "fig4_scenario_comparison_with_online.png")


def plot_improvement(df: pd.DataFrame, out_dir: Path, target_map="2lane", behavior="IDQN"):
    """
    Fig 5: online fine-tuning improvement percentage
    Improvement = (student_delay - online_delay) / student_delay * 100
    """
    sub = df[
        (df["map"] == target_map)
        & (df["behavior_policy"] == behavior)
        & (df["online_iters"] > 0)
        & (df["online_delay"] > 0)
    ].copy()

    if sub.empty:
        print(f"[SKIP] Fig5: no online fine-tuning data for {target_map}, {behavior}")
        return

    sub["improvement_pct"] = (sub["student_delay"] - sub["online_delay"]) / sub["student_delay"] * 100

    grouped = (
        sub.groupby("online_iters", as_index=False)
        .agg(mean_improvement=("improvement_pct", "mean"), std_improvement=("improvement_pct", "std"))
        .sort_values("online_iters")
    )

    plt.figure(figsize=(8, 5))

    if grouped["std_improvement"].notna().sum() > 0:
        plt.errorbar(
            grouped["online_iters"],
            grouped["mean_improvement"],
            yerr=grouped["std_improvement"].fillna(0),
            marker="o",
            capsize=4,
        )
    else:
        plt.plot(grouped["online_iters"], grouped["mean_improvement"], marker="o")

    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Online Fine-tuning Episodes")
    plt.ylabel("Improvement over Student (%)")
    plt.title(f"Online Fine-tuning Improvement ({target_map}, {behavior})")
    plt.grid(True, alpha=0.3)

    for _, r in grouped.iterrows():
        plt.text(
            r["online_iters"],
            r["mean_improvement"],
            f"{r['mean_improvement']:.1f}%",
            ha="center",
            va="bottom",
        )

    save_plot(out_dir / "fig5_online_improvement.png")


def plot_model_efficiency_reference(out_dir: Path):
    """
    Fig 6: 模型效率参考图。
    这里使用论文 Table 2 的数值：
    Teacher: 19.44M params, 520s
    Student: 1.84M params, 326s
    Adapter: 0.002M params, 35s
    """
    labels = ["Teacher", "Student", "Adapter"]
    params = [19.44, 1.84, 0.002]
    times = [520, 326, 35]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, params)
    plt.ylabel("Number of Parameters (M)")
    plt.title("Model Size Comparison")
    for i, v in enumerate(params):
        plt.text(i, v, f"{v:g}", ha="center", va="bottom")
    save_plot(out_dir / "fig6a_model_size_reference.png")

    plt.figure(figsize=(7, 5))
    plt.bar(labels, times)
    plt.ylabel("Training Time (s)")
    plt.title("Training Time Comparison")
    for i, v in enumerate(times):
        plt.text(i, v, f"{v:g}", ha="center", va="bottom")
    save_plot(out_dir / "fig6b_training_time_reference.png")

def plot_robust_comparison(df: pd.DataFrame, out_dir: Path, target_map="2lane", behavior="IDQN", online_iters=3):
    """
    Compare:
    - clean DTLight
    - delayed/noisy DTLight without recovery
    - Robust-DTLight with EMA / linear recovery
    """
    sub = df[
        (df["map"] == target_map)
        & (df["behavior_policy"] == behavior)
        & (df["online_iters"] == online_iters)
    ].copy()

    if sub.empty:
        print(f"[SKIP] Robust comparison: no data for {target_map}, {behavior}, online={online_iters}")
        return

    sub["plot_delay"] = sub.apply(effective_delay, axis=1)

    def variant_name(row):
        if row.get("obs_delay", 0) == 0 and row.get("obs_noise_std", 0.0) == 0:
            return "Clean"
        if row.get("robust_filter", "none") == "none":
            return "Delayed/Noisy"
        return f"Robust-{row.get('robust_filter')}"

    sub["variant"] = sub.apply(variant_name, axis=1)

    grouped = (
        sub.groupby("variant", as_index=False)
        .agg(mean_delay=("plot_delay", "mean"))
    )

    order = ["Clean", "Delayed/Noisy", "Robust-ema", "Robust-linear"]
    grouped["order"] = grouped["variant"].apply(lambda x: order.index(x) if x in order else 99)
    grouped = grouped.sort_values("order")

    plt.figure(figsize=(8, 5))
    plt.bar(grouped["variant"], grouped["mean_delay"])
    plt.ylabel("Average Delay (seconds)")
    plt.title(f"Robust-DTLight Comparison ({target_map}, online={online_iters})")

    for i, v in enumerate(grouped["mean_delay"]):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")

    save_plot(out_dir / "fig7_robust_dtlight_comparison.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", type=str, default="runs")
    parser.add_argument("--summary_csv", type=str, default="runs/results_summary.csv")
    parser.add_argument("--out_dir", type=str, default="figures")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild summary CSV from runs/*/console.log")
    parser.add_argument("--target_map", type=str, default="2lane")
    parser.add_argument("--behavior", type=str, default="IDQN")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    summary_csv = Path(args.summary_csv)
    out_dir = Path(args.out_dir)

    if args.rebuild or not summary_csv.exists():
        df = rebuild_summary(runs_dir, summary_csv)
        if df.empty:
            return
    else:
        df = load_summary(summary_csv)

    print("\n[DATA]")
    print(df)

    plot_stage_comparison(df, out_dir, target_map=args.target_map, behavior=args.behavior)
    plot_online_episode_curve(df, out_dir, target_map=args.target_map, behavior=args.behavior)
    plot_behavior_policy_comparison(df, out_dir, target_map=args.target_map, online_iters=0)
    plot_scenario_comparison(df, out_dir, behavior=args.behavior, online_iters=0)
    plot_scenario_comparison_with_online(df, out_dir, behavior=args.behavior, online_iters=3)
    plot_improvement(df, out_dir, target_map=args.target_map, behavior=args.behavior)
    plot_robust_comparison(df, out_dir, target_map=args.target_map, behavior=args.behavior, online_iters=3)
    plot_model_efficiency_reference(out_dir)

    print("\n[DONE] All available figures generated.")


if __name__ == "__main__":
    main()