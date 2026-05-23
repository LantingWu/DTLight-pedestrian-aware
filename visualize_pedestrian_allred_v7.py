from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


def read_text_auto(path: Path):
    raw = path.read_bytes()

    for enc in ["utf-8-sig", "utf-16", "utf-16-le", "gbk", "latin1"]:
        try:
            text = raw.decode(enc)
            if "PED_FINAL_STATS" in text or "FINAL_RESULT" in text:
                return text
        except Exception:
            continue

    return raw.decode("utf-8", errors="ignore")


def parse_ped_stats(console_log: Path):
    text = read_text_auto(console_log)
    stats = None

    for line in text.splitlines():
        if "[PED_FINAL_STATS]" in line:
            payload = line.split("[PED_FINAL_STATS]", 1)[1].strip()
            try:
                stats = json.loads(payload)
            except Exception:
                pass

    return stats


def effective_vehicle_delay(row):
    if row.get("online_iters", 0) > 0 and row.get("online_delay", 0) > 0:
        return row["online_delay"]
    if row.get("student_delay", 0) > 0:
        return row["student_delay"]
    return row.get("teacher_delay", 0)


def variant_name(exp):
    if "original_none" in exp or "pednone" in exp:
        return "Original DTLight\nNo pedestrian phase"
    if "fixed_zero" in exp:
        return "Fixed 30s service\nNo pedestrians"
    if "fixed_low" in exp:
        return "Low pedestrians\nFixed 30s service"
    if "aware_low" in exp:
        return "Low pedestrians\nAware early service"
    if "fixed_high" in exp:
        return "High pedestrians\nFixed 30s service"
    if "aware_high" in exp:
        return "High pedestrians\nAware early service"
    return exp


def sort_order(name):
    order = [
        "Original DTLight\nNo pedestrian phase",
        "Fixed 30s service\nNo pedestrians",
        "Low pedestrians\nFixed 30s service",
        "Low pedestrians\nAware early service",
        "High pedestrians\nFixed 30s service",
        "High pedestrians\nAware early service",
    ]
    return order.index(name) if name in order else 99


def draw_bar(df, x_col, y_col, title, ylabel, out_path):
    plt.figure(figsize=(10, 5))
    plt.bar(df[x_col], df[y_col])
    plt.ylabel(ylabel)
    plt.title(title)

    for i, v in enumerate(df[y_col]):
        try:
            label = f"{float(v):.2f}"
        except Exception:
            label = str(v)
        plt.text(i, v, label, ha="center", va="bottom")

    plt.xticks(rotation=18, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[FIG] Saved: {out_path}")


def main():
    summary_path = Path("runs/results_summary.csv")
    if not summary_path.exists():
        raise FileNotFoundError("Cannot find runs/results_summary.csv. Run visualize_dtlight_results.py --rebuild first.")

    df = pd.read_csv(summary_path)

    sub = df[df["experiment"].str.startswith("PEDE_")].copy()

    if sub.empty:
        # fallback, useful if user also keeps older experiment names
        sub = df[df["experiment"].str.startswith(("PEDD_", "PEDC_"))].copy()

    if sub.empty:
        raise RuntimeError("No PEDE_/PEDD_/PEDC_ pedestrian experiments found in results_summary.csv.")

    rows = []

    for _, row in sub.iterrows():
        log_path = Path(row["console_log"])
        stats = parse_ped_stats(log_path) or {}

        vehicle_delay = effective_vehicle_delay(row)
        avg_ped_wait = float(stats.get("avg_ped_wait_seconds", 0.0))
        combined_cost = vehicle_delay + avg_ped_wait

        rows.append({
            "experiment": row["experiment"],
            "variant": variant_name(row["experiment"]),
            "vehicle_delay": vehicle_delay,
            "avg_ped_wait_seconds": avg_ped_wait,
            "combined_wait_cost": combined_cost,
            "total_arrivals": int(stats.get("total_arrivals", 0)),
            "total_served": int(stats.get("total_served", 0)),
            "remaining_queue": int(stats.get("remaining_queue", 0)),
            "service_rate": float(stats.get("service_rate", 0.0)),
            "fixed_service_events": int(stats.get("fixed_service_events", 0)),
            "early_service_events": int(stats.get("early_service_events", 0)),
            "total_service_events": int(stats.get("total_service_events", 0)),
            "total_service_seconds": float(stats.get("total_service_seconds", 0.0)),
            "avg_service_seconds": float(stats.get("avg_service_seconds", 0.0)),
            "avg_fixed_service_seconds": float(stats.get("avg_fixed_service_seconds", 0.0)),
            "avg_early_service_seconds": float(stats.get("avg_early_service_seconds", 0.0)),
        })

    result = pd.DataFrame(rows)
    result["order"] = result["variant"].apply(sort_order)
    result = result.sort_values("order")

    print(result.to_string(index=False))

    out_dir = Path("figures")
    out_dir.mkdir(exist_ok=True)

    draw_bar(
        result, "variant", "vehicle_delay",
        "All-Red Pedestrian Service: Vehicle Delay",
        "Vehicle Average Delay (seconds)",
        out_dir / "fig41_pede_v7_vehicle_delay.png",
    )

    draw_bar(
        result, "variant", "avg_ped_wait_seconds",
        "All-Red Dynamic Pedestrian Service: Pedestrian Waiting Time",
        "Pedestrian Average Waiting Time (seconds)",
        out_dir / "fig42_pede_v7_ped_wait.png",
    )

    draw_bar(
        result, "variant", "combined_wait_cost",
        "All-Red Dynamic Pedestrian Service: Combined Waiting Cost",
        "Vehicle Delay + Pedestrian Waiting",
        out_dir / "fig43_pede_v7_combined_cost.png",
    )

    draw_bar(
        result, "variant", "service_rate",
        "All-Red Dynamic Pedestrian Service: Pedestrian Service Rate",
        "Service Rate",
        out_dir / "fig44_pede_v7_service_rate.png",
    )

    draw_bar(
        result, "variant", "fixed_service_events",
        "All-Red Pedestrian Service: Fixed Service Events",
        "Fixed Service Events",
        out_dir / "fig45_pede_v7_fixed_service_events.png",
    )

    draw_bar(
        result, "variant", "early_service_events",
        "All-Red Pedestrian Service: Dynamic Service Events",
        "Early Service Events",
        out_dir / "fig46_pede_v7_dynamic_service_events.png",
    )

    draw_bar(
        result, "variant", "avg_service_seconds",
        "All-Red Pedestrian Service: Average Service Duration",
        "Average Service Duration (seconds)",
        out_dir / "fig47_pede_v7_avg_service_duration.png",
    )

    result.to_csv("runs/pedestrian_allred_v7_summary.csv", index=False, encoding="utf-8-sig")
    print("[OK] Saved table: runs/pedestrian_allred_v7_summary.csv")


if __name__ == "__main__":
    main()
