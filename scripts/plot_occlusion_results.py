import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 14,
    "axes.titlesize": 16,
    "axes.labelsize": 14,
    "legend.fontsize": 12
})

def plot_metric(ax, df, metric, ylabel, highlight=False):
    for model, g in df.groupby("model"):
        g = g.sort_values(["mask_ratio", "window_len"])

        x = list(range(len(g)))
        labels = [f"r={r}\nw={w}" for r, w in zip(g["mask_ratio"], g["window_len"])]

        if highlight and model == "proposal_vabone":
            ax.plot(x, g[metric], marker="o", linewidth=3, label=model)
        else:
            ax.plot(x, g[metric], marker="o", linewidth=2, alpha=0.8, label=model)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)

    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--outdir", default="plots_occlusion")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # === y軸統一用（MPJPE系） ===
    mpjpe_min = df[["overall_mpjpe", "occluded_mpjpe", "visible_mpjpe"]].min().min()
    mpjpe_max = df[["overall_mpjpe", "occluded_mpjpe", "visible_mpjpe"]].max().max()

    # === 図サイズ拡大 ===
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Acceleration
    plot_metric(axes[0,0], df, "acc_error", "Acceleration error (mm/s²)")
    
    # Occluded（強調）
    plot_metric(axes[0,1], df, "occluded_mpjpe", "Occluded MPJPE (mm)", highlight=True)
    axes[0,1].set_ylim(mpjpe_min, mpjpe_max)

    # Overall
    plot_metric(axes[1,0], df, "overall_mpjpe", "Overall MPJPE (mm)")
    axes[1,0].set_ylim(mpjpe_min, mpjpe_max)

    # Visible
    plot_metric(axes[1,1], df, "visible_mpjpe", "Visible MPJPE (mm)")
    axes[1,1].set_ylim(mpjpe_min, mpjpe_max)

    plt.tight_layout()
    plt.savefig(outdir / "summary.png", dpi=400)
    plt.close()

if __name__ == "__main__":
    main()