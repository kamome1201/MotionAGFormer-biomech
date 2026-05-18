import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from utils.tools import get_config
from data.reader.motion_dataset import MotionDataset3D

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/h36m/MotionAGFormer-light.yaml")
    parser.add_argument("--split", default="train", choices=["train", "test"])
    parser.add_argument("--outdir", default="plots_input_confidence")
    parser.add_argument("--max-batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    cfg = get_config(args.config)
    ds = MotionDataset3D(cfg, cfg.subset_list, args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    conf_list = []

    for i, (x, y) in enumerate(loader):
        # x: [B, T, J, 3]
        conf = x[..., 2].detach().cpu().numpy()
        conf_list.append(conf)

        if i + 1 >= args.max_batches:
            break

    conf = np.concatenate(conf_list, axis=0)  # [N, T, J]

    print("conf shape:", conf.shape)
    print("min:", conf.min())
    print("max:", conf.max())
    print("mean:", conf.mean())
    print("std:", conf.std())
    print("percentiles:", np.percentile(conf, [0, 1, 5, 25, 50, 75, 95, 99, 100]))

    # 1. histogram
    plt.figure(figsize=(8, 6))
    plt.hist(conf.reshape(-1), bins=80)
    plt.xlabel("Channel 2 value")
    plt.ylabel("Frequency")
    plt.title("Distribution of input channel 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "confidence_histogram.png", dpi=300)
    plt.close()

    # 2. mean confidence over time
    conf_time = conf.mean(axis=(0, 2))  # [T]
    plt.figure(figsize=(10, 5))
    plt.plot(conf_time)
    plt.xlabel("Frame")
    plt.ylabel("Mean channel 2 value")
    plt.title("Mean input channel 2 over time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "confidence_over_time.png", dpi=300)
    plt.close()

    # 3. mean confidence by joint
    conf_joint = conf.mean(axis=(0, 1))  # [J]

    joint_names = [
        "0 root", "1 R hip", "2 R knee", "3 R ankle",
        "4 L hip", "5 L knee", "6 L ankle",
        "7 spine", "8 thorax", "9 neck", "10 head",
        "11 L sh.", "12 L elbow", "13 L wrist",
        "14 R sh.", "15 R elbow", "16 R wrist",
    ]

    plt.figure(figsize=(12, 6))
    plt.bar(np.arange(len(conf_joint)), conf_joint)
    plt.xticks(np.arange(len(conf_joint)), joint_names, rotation=35, ha="right")
    plt.xlabel("Joint")
    plt.ylabel("Mean channel 2 value")
    plt.title("Mean input channel 2 by joint")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "confidence_by_joint.png", dpi=300)
    plt.close()

    print(f"Saved plots to: {outdir}")


if __name__ == "__main__":
    main()