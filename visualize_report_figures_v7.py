from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)


def load_v7_results():
    path = Path("runs/pedestrian_allred_v7_summary.csv")
    if not path.exists():
        raise FileNotFoundError(
            "Cannot find runs/pedestrian_allred_v7_summary.csv. "
            "Run visualize_pedestrian_allred_v7.py first."
        )

    df = pd.read_csv(path)

    # 只保留 v7 最终结果，避免旧版本混进去
    if "experiment" in df.columns:
        df = df[df["experiment"].astype(str).str.endswith("_v7")].copy()

    # 去掉旧实验或重复实验，只保留 report 最终需要的五类
    keep_keywords = [
        "fixed_zero_v7",
        "fixed_low_v7",
        "aware_low_v7",
        "fixed_high_v7",
        "aware_high_v7",
    ]

    rows = []
    for key in keep_keywords:
        sub = df[df["experiment"].astype(str).str.contains(key, regex=False)]
        if not sub.empty:
            rows.append(sub.iloc[-1])

    if not rows:
        raise ValueError("No final v7 rows found. Check experiment names.")

    df = pd.DataFrame(rows)

    label_map = {
        "fixed_zero_v7": "Fixed-zero",
        "fixed_low_v7": "Fixed-low",
        "aware_low_v7": "Aware-low",
        "fixed_high_v7": "Fixed-high",
        "aware_high_v7": "Aware-high",
    }

    labels = []
    for exp in df["experiment"].astype(str):
        found = None
        for key, value in label_map.items():
            if key in exp:
                found = value
                break
        labels.append(found if found is not None else exp)

    df["short_label"] = labels

    order_map = {
        "Fixed-zero": 0,
        "Fixed-low": 1,
        "Aware-low": 2,
        "Fixed-high": 3,
        "Aware-high": 4,
    }
    df["plot_order"] = df["short_label"].map(order_map)
    df = df.sort_values("plot_order").reset_index(drop=True)

    return df


def save_tradeoff_scatter(df):
    fixed_mask = df["short_label"].str.startswith("Fixed")
    aware_mask = df["short_label"].str.startswith("Aware")

    x = df["vehicle_delay"].astype(float)
    y = df["avg_ped_wait_seconds"].astype(float)
    c = df["combined_wait_cost"].astype(float)

    plt.figure(figsize=(7.2, 4.8))

    # 固定策略
    plt.scatter(
        x[fixed_mask],
        y[fixed_mask],
        s=140,
        marker="s",
        edgecolors="black",
        linewidths=0.8,
        label="Fixed all-red service",
        alpha=0.85,
    )

    # 动态策略
    plt.scatter(
        x[aware_mask],
        y[aware_mask],
        s=160,
        marker="o",
        edgecolors="black",
        linewidths=0.8,
        label="Dynamic aware service",
        alpha=0.90,
    )

    for _, row in df.iterrows():
        plt.annotate(
            row["short_label"],
            (row["vehicle_delay"], row["avg_ped_wait_seconds"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )

    plt.xlabel("Vehicle average delay (s)")
    plt.ylabel("Pedestrian average waiting time (s)")
    plt.title("Vehicle-Pedestrian Waiting Trade-off")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.45)
    plt.legend(frameon=False, loc="best")

    # 用箭头强调 fixed -> aware 的变化
    def add_arrow(src_label, dst_label):
        src = df[df["short_label"] == src_label].iloc[0]
        dst = df[df["short_label"] == dst_label].iloc[0]
        plt.annotate(
            "",
            xy=(dst["vehicle_delay"], dst["avg_ped_wait_seconds"]),
            xytext=(src["vehicle_delay"], src["avg_ped_wait_seconds"]),
            arrowprops=dict(arrowstyle="->", lw=1.3, alpha=0.75),
        )

    if {"Fixed-low", "Aware-low"}.issubset(set(df["short_label"])):
        add_arrow("Fixed-low", "Aware-low")
    if {"Fixed-high", "Aware-high"}.issubset(set(df["short_label"])):
        add_arrow("Fixed-high", "Aware-high")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_report_tradeoff_scatter_v7.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_combined_cost_bar(df):
    labels = df["short_label"].tolist()
    values = df["combined_wait_cost"].astype(float).tolist()

    plt.figure(figsize=(7.2, 4.4))
    bars = plt.bar(labels, values, edgecolor="black", linewidth=0.6)

    plt.ylabel("Combined waiting cost")
    plt.title("Combined Vehicle-Pedestrian Waiting Cost")
    plt.xticks(rotation=25, ha="right")
    plt.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    for bar, val in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_report_combined_cost_v7.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_service_policy_bar(df):
    labels = df["short_label"].tolist()
    events = df["total_service_events"].astype(float).tolist()
    avg_time = df["avg_service_seconds"].astype(float).tolist()

    xpos = np.arange(len(labels))
    width = 0.38

    fig, ax1 = plt.subplots(figsize=(7.2, 4.4))

    bars1 = ax1.bar(
        xpos - width / 2,
        events,
        width,
        edgecolor="black",
        linewidth=0.6,
        label="Service events",
    )
    ax1.set_ylabel("Number of service events")
    ax1.set_xticks(xpos)
    ax1.set_xticklabels(labels, rotation=25, ha="right")
    ax1.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.45)

    ax2 = ax1.twinx()
    bars2 = ax2.bar(
        xpos + width / 2,
        avg_time,
        width,
        edgecolor="black",
        linewidth=0.6,
        alpha=0.55,
        label="Avg service time",
    )
    ax2.set_ylabel("Average service time (s)")

    ax1.set_title("Pedestrian Service Policy Statistics")

    # 合并图例
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper right")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "fig_report_service_policy_v7.png", dpi=300, bbox_inches="tight")
    plt.close()


def save_latex_table(df):
    cols = [
        "short_label",
        "vehicle_delay",
        "avg_ped_wait_seconds",
        "combined_wait_cost",
        "service_rate",
        "total_service_events",
        "avg_service_seconds",
    ]
    out = df[cols].copy()
    out.columns = [
        "Scenario",
        "Vehicle Delay",
        "Ped. Wait",
        "Combined Cost",
        "Service Rate",
        "Events",
        "Avg Service Time",
    ]

    for col in ["Vehicle Delay", "Ped. Wait", "Combined Cost", "Service Rate", "Avg Service Time"]:
        out[col] = out[col].astype(float).map(lambda v: f"{v:.2f}")
    out["Events"] = out["Events"].astype(int)

    latex = out.to_latex(index=False, escape=False)
    Path("runs/report_v7_table_latex.txt").write_text(latex, encoding="utf-8")


def main():
    df = load_v7_results()
    print(df[[
        "short_label",
        "vehicle_delay",
        "avg_ped_wait_seconds",
        "combined_wait_cost",
        "service_rate",
        "total_service_events",
        "avg_service_seconds",
    ]].to_string(index=False))

    save_tradeoff_scatter(df)
    save_combined_cost_bar(df)
    save_service_policy_bar(df)
    save_latex_table(df)

    print("\nSaved figures:")
    print("figures/fig_report_tradeoff_scatter_v7.png")
    print("figures/fig_report_combined_cost_v7.png")
    print("figures/fig_report_service_policy_v7.png")
    print("runs/report_v7_table_latex.txt")


if __name__ == "__main__":
    main()