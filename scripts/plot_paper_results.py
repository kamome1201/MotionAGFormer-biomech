import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

csv_path = "scripts/paper_occlusion_results.csv"
outdir = Path("paper_figures")
outdir.mkdir(exist_ok=True)

df = pd.read_csv(csv_path)

condition_order = ["r0.1_w15", "r0.2_w30", "r0.3_w60"]
model_order = [
    "baseline",
    "vabone_first",
    "vabone_median",
    "biomech_3stream",
]

label_map = {
    "baseline": "Baseline",
    "vabone_first": "Motion+Structure\n(first bone)",
    "vabone_median": "Motion+Structure\n(median bone)",
    "biomech_3stream": "Biomech\n3-stream",
}

def plot_metric(metric, ylabel, filename):
    plt.figure(figsize=(8.5, 5.2))

    for model in model_order:
        sub = df[df["model"] == model].set_index("condition").loc[condition_order]
        lw = 3.2 if model == "biomech_3stream" else 2.2
        marker = "o"
        plt.plot(
            condition_order,
            sub[metric],
            marker=marker,
            linewidth=lw,
            label=label_map[model],
        )

    plt.xlabel("Occlusion condition")
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(outdir / filename, dpi=300)
    plt.close()

plot_metric("occluded_mpjpe", "Occluded-joint MPJPE (mm)", "main_occluded_mpjpe.png")
plot_metric("overall_mpjpe", "Overall MPJPE (mm)", "overall_mpjpe.png")
plot_metric("visible_mpjpe", "Visible-joint MPJPE (mm)", "visible_mpjpe.png")
plot_metric("acc_error", "Acceleration error (mm/s²)", "acc_error.png")

print(f"Saved figures to {outdir}")