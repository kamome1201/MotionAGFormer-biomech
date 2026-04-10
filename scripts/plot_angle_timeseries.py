import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def safe_norm(x, axis=-1, eps=1e-8):
    return np.sqrt(np.clip(np.sum(x * x, axis=axis), a_min=eps, a_max=None))


def joint_angle_deg(a, b, c, eps=1e-8):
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


ANGLE_SPECS = {
    "left_elbow": (11, 12, 13),
    "right_elbow": (14, 15, 16),
    "left_knee": (4, 5, 6),
    "right_knee": (1, 2, 3),
}


def get_angle_curve(data, clip_idx, joint_name):
    ia, ib, ic = ANGLE_SPECS[joint_name]
    clip = data[clip_idx]  # (T,17,3)
    a = clip[:, ia, :]
    b = clip[:, ib, :]
    c = clip[:, ic, :]
    return joint_angle_deg(a, b, c)  # (T,)


def plot_curve(base, comp, gt, clip_idx, joint_name, outpath):
    base_curve = get_angle_curve(base, clip_idx, joint_name)
    comp_curve = get_angle_curve(comp, clip_idx, joint_name)
    gt_curve = get_angle_curve(gt, clip_idx, joint_name) if gt is not None else None

    t = np.arange(len(base_curve))

    plt.figure(figsize=(8, 4.5))
    plt.plot(t, base_curve, label="baseline")
    plt.plot(t, comp_curve, label="angle_range")
    if gt_curve is not None:
        plt.plot(t, gt_curve, label="GT")

    plt.axhline(5, linestyle="--")
    plt.axhline(175, linestyle="--")
    plt.xlabel("Frame")
    plt.ylabel("Angle [deg]")
    plt.title(f"{joint_name} angle over time (clip {clip_idx})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--comp", required=True)
    parser.add_argument("--gt", default=None)
    parser.add_argument("--clip-idx", type=int, default=0)
    parser.add_argument("--joint", default="right_knee",
                        choices=["left_elbow", "right_elbow", "left_knee", "right_knee"])
    parser.add_argument("--out", default="figures/angle_curve.png")
    args = parser.parse_args()

    base = np.load(args.base)
    comp = np.load(args.comp)
    gt = np.load(args.gt) if args.gt else None

    outpath = Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)

    plot_curve(base, comp, gt, args.clip_idx, args.joint, outpath)
    print(f"[INFO] Saved: {outpath}")


if __name__ == "__main__":
    main()