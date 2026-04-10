import argparse
import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def safe_norm(x, axis=-1, eps=1e-8):
    return np.sqrt(np.clip(np.sum(x * x, axis=axis), a_min=eps, a_max=None))


def joint_angle_deg(a, b, c, eps=1e-8):
    """
    a, b, c: (..., 3)
    returns: (...,)
    angle ABC in degrees
    """
    ba = a - b
    bc = c - b

    ba_norm = safe_norm(ba, axis=-1, eps=eps)[..., None]
    bc_norm = safe_norm(bc, axis=-1, eps=eps)[..., None]

    ba_unit = ba / ba_norm
    bc_unit = bc / bc_norm

    cos_theta = np.sum(ba_unit * bc_unit, axis=-1)
    cos_theta = np.clip(cos_theta, -1.0 + 1e-6, 1.0 - 1e-6)
    theta = np.degrees(np.arccos(cos_theta))
    return theta


def extract_joint_angles(data):
    """
    data: (N, T, 17, 3)
    Returns dict of flattened angle arrays
    H36M-like indexing assumed:
      left_elbow  = (11,12,13)
      right_elbow = (14,15,16)
      left_knee   = (4,5,6)
      right_knee  = (1,2,3)
    """
    angle_specs = {
        "left_elbow": (11, 12, 13),
        "right_elbow": (14, 15, 16),
        "left_knee": (4, 5, 6),
        "right_knee": (1, 2, 3),
    }

    out = {}
    for name, (ia, ib, ic) in angle_specs.items():
        a = data[:, :, ia, :]
        b = data[:, :, ib, :]
        c = data[:, :, ic, :]
        theta = joint_angle_deg(a, b, c)  # (N, T)
        out[name] = theta.reshape(-1)
    return out


def plot_histograms(base_angles, comp_angles, comp_label, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    ranges = {
        "left_elbow": (0, 180),
        "right_elbow": (0, 180),
        "left_knee": (0, 180),
        "right_knee": (0, 180),
    }

    for joint_name in base_angles.keys():
        plt.figure(figsize=(7, 5))
        plt.hist(base_angles[joint_name], bins=60, range=ranges[joint_name], alpha=0.6, density=True, label="baseline")
        plt.hist(comp_angles[joint_name], bins=60, range=ranges[joint_name], alpha=0.6, density=True, label=comp_label)

        # plausible range lines
        plt.axvline(5, linestyle="--")
        plt.axvline(175, linestyle="--")

        plt.xlabel("Angle [deg]")
        plt.ylabel("Density")
        plt.title(f"Angle distribution: {joint_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(outdir / f"{joint_name}_hist.png", dpi=300)
        plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="baseline pred.npy")
    parser.add_argument("--comp", required=True, help="comparison pred.npy")
    parser.add_argument("--comp-label", default="angle_range", help="label for comparison")
    parser.add_argument("--outdir", default="figures/angle_hist", help="output directory")
    args = parser.parse_args()

    base = np.load(args.base)   # (N,T,17,3)
    comp = np.load(args.comp)

    base_angles = extract_joint_angles(base)
    comp_angles = extract_joint_angles(comp)

    plot_histograms(base_angles, comp_angles, args.comp_label, args.outdir)

    print(f"[INFO] Saved histograms to: {args.outdir}")


if __name__ == "__main__":
    main()