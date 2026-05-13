import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from data.reader.motion_dataset import MotionDataset3D
from utils.learning import load_model
from utils.tools import get_config, set_random_seed
import random

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 28,
    "axes.labelsize": 24,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 18,
})

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-file", default="best_epoch.pth.tr")
    parser.add_argument("--outdir", default="plots_fusion_weights")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use_motion_fusion", action="store_true")

    parser.add_argument("--mask-mode", default="window", choices=["random", "joint", "window"])
    parser.add_argument("--mask-ratio", type=float, default=0.2)
    parser.add_argument("--window-len", type=int, default=30)

    return parser.parse_args()

def apply_occlusion(x, mask_ratio=0.2, window_len=30):
    B, T, J, C = x.shape

    x_occ = x.clone()

    occ_mask = torch.zeros((B, T, J), dtype=torch.bool, device=x.device)

    n_mask = max(1, int(J * mask_ratio))

    for b in range(B):

        joints = torch.randperm(J, device=x.device)[:n_mask]

        start = random.randint(0, max(0, T - window_len))
        end = start + window_len

        occ_mask[b, start:end, joints] = True

    x_occ[occ_mask] = 0.0

    return x_occ, occ_mask

def collect_fusion_weights(model):
    net = model.module if hasattr(model, "module") else model

    layer_weights = []
    for layer in net.layers:
        if hasattr(layer, "last_fusion_weights") and layer.last_fusion_weights is not None:
            w = layer.last_fusion_weights.detach().cpu().numpy()  # [B, T, J, 3]
            layer_weights.append(w)

    if len(layer_weights) == 0:
        return None

    return np.stack(layer_weights, axis=0)  # [L, B, T, J, 3]

def main():
    args_cli = parse_args()
    set_random_seed(args_cli.seed)

    cfg = get_config(args_cli.config)
    cfg.use_motion_fusion = args_cli.use_motion_fusion
    cfg.use_rwkv_temporal = False
    cfg.use_hard_constraint = False

    device = "cuda" if torch.cuda.is_available() else "cpu"

    dataset = MotionDataset3D(cfg, cfg.subset_list, "test")
    loader = DataLoader(
        dataset,
        batch_size=args_cli.batch_size,
        shuffle=False,
        num_workers=args_cli.num_workers,
        pin_memory=True,
    )

    model = load_model(cfg)
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model)

    ckpt_path = os.path.join(args_cli.checkpoint, args_cli.checkpoint_file)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    outdir = Path(args_cli.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    all_weights = []
    all_weights_clean = []
    all_weights_occ = []
    all_occ_masks = []

    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            x = x.to(device)

            # -------------------------
            # 1) clean input
            # -------------------------
            _ = model(x)
            w_clean = collect_fusion_weights(model)

            # -------------------------
            # 2) occluded input
            # -------------------------
            x_occ, occ_mask = apply_occlusion(
                x,
                mask_ratio=args_cli.mask_ratio,
                window_len=args_cli.window_len,
            )

            _ = model(x_occ)
            w_occ = collect_fusion_weights(model)

            if w_clean is not None and w_occ is not None:
                all_weights_clean.append(w_clean)
                all_weights_occ.append(w_occ)
                all_occ_masks.append(occ_mask.detach().cpu().numpy())

            if i >= 20:
                break

    all_weights_clean = np.concatenate(all_weights_clean, axis=1)  # [L, N, T, J, 3]
    all_weights_occ = np.concatenate(all_weights_occ, axis=1)      # [L, N, T, J, 3]
    all_occ_masks = np.concatenate(all_occ_masks, axis=0)          # [N, T, J]

    np.save(outdir / "fusion_weights_clean.npy", all_weights_clean)
    np.save(outdir / "fusion_weights_occ.npy", all_weights_occ)
    np.save(outdir / "occlusion_mask.npy", all_occ_masks)

    all_weights = all_weights_occ

    np.save(outdir / "fusion_weights.npy", all_weights)

    # 全体平均: [L, 3]
    mean_by_layer = all_weights.mean(axis=(1, 2, 3))

    labels = ["Transformer/global α", "GCN/local β", "Biomech γ"]

    plt.figure(figsize=(20, 10)) # [changed in 20260513] plt.figure(figsize=(10, 5))
    for k in range(3):
        plt.plot(mean_by_layer[:, k], marker="o", label=labels[k])
    plt.xlabel("Layer")
    plt.ylabel("Mean fusion weight")
    plt.title("Mean fusion weights by layer")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "fusion_weights_by_layer.png", dpi=400) # [changed in 20260513] plt.savefig(outdir / "fusion_weights_by_layer.png", dpi=300) 

    # 全層平均の joint別 γ
    # Joint-wise distribution of biomechanical stream weight gamma
    # all_weights: [L, N, T, J, 3]
    gamma = all_weights[..., 2]  # [L, N, T, J]
    J = gamma.shape[-1]

    joint_names = [
        "0\nroot", "1\nR hip", "2\nR knee", "3\nR ankle",
        "4\nL hip", "5\nL knee", "6\nL ankle",
        "7\nspine", "8\nthorax", "9\nneck", "10\nhead",
        "11\nL sh.", "12\nL elbow", "13\nL wrist",
        "14\nR sh.", "15\nR elbow", "16\nR wrist",
    ]

    # joint_names = [
    #     "0\nroot",
    #     "1\nR\nhip",
    #     "2\nR\nknee",
    #     "3\nR\nankle",
    #     "4\nL\nhip",
    #     "5\nL\nknee",
    #     "6\nL\nankle",
    #     "7\nspine",
    #     "8\nthorax",
    #     "9\nneck",
    #     "10\nhead",
    #     "11\nL\nsh.",
    #     "12\nL\nelbow",
    #     "13\nL\nwrist",
    #     "14\nR\nsh.",
    #     "15\nR\nelbow",
    #     "16\nR\nwrist",
    # ]

    gamma_by_joint_values = [
        gamma[..., j].reshape(-1) for j in range(J)
    ]
    gamma_by_joint_mean = np.array([v.mean() for v in gamma_by_joint_values])

    plt.figure(figsize=(20, 10))# [changed in 20260513] plt.figure(figsize=(12, 5.5))
    box = plt.boxplot(
        gamma_by_joint_values,
        positions=np.arange(J),
        widths=0.55,
        showfliers=False,
        patch_artist=True,
    )

    for patch in box["boxes"]:
        patch.set_alpha(0.45)

    plt.plot(
        np.arange(J),
        gamma_by_joint_mean,
        marker="o",
        linewidth=3.0, # [changed in 20260513] linewidth=2.5, 
        label="Mean",
    )

    # plt.xticks(np.arange(J), joint_names, fontsize=30)# [changed in 20260513] plt.xticks(np.arange(J), joint_names, fontsize=11)
    # [changed as follows in 20260513] 
    plt.xticks(
        np.arange(J),
        joint_names,
        rotation=35,
        ha="right",
        fontsize=28,
    )

    plt.yticks(fontsize=30)# [changed in 20260513] plt.yticks(fontsize=12)
    plt.xlabel("Joint index in the Human3.6M skeleton", fontsize=34)# [changed in 20260513] plt.xlabel("Joint index in the Human3.6M skeleton", fontsize=13)
    plt.ylabel(r"Biomechanical stream weight $\gamma$", fontsize=34)# [changed in 20260513] plt.ylabel(r"Biomechanical stream weight $\gamma$", fontsize=13)
    plt.title("Joint-wise contribution of the biomechanical stream", fontsize=38)# [changed in 20260513] plt.title("Joint-wise contribution of the biomechanical stream", fontsize=15)
    plt.grid(True, axis="y", alpha=0.3)
    plt.legend(fontsize=28)# [changed in 20260513] plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(outdir / "biomech_weight_by_joint_boxplot.png", dpi=400)
    plt.savefig(outdir / "biomech_weight_by_joint_boxplot.pdf")
    plt.close()

    # 時間方向の平均 γ
    # [T]
    gamma_by_time = all_weights[..., 2].mean(axis=(0, 1, 3))

    plt.figure(figsize=(12, 5))
    plt.plot(gamma_by_time)
    plt.xlabel("Frame")
    plt.ylabel("Mean biomech weight γ")
    plt.title("Biomech stream weight over time")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "biomech_weight_over_time.png", dpi=300)
    plt.close()

    print(f"Saved fusion weight plots to: {outdir}")
    print("Mean weights over all layers/data:")
    print("alpha/global :", all_weights[..., 0].mean())
    print("beta/local   :", all_weights[..., 1].mean())
    print("gamma/biomech:", all_weights[..., 2].mean())

    # 比較グラフを追加
    # clean vs occlusion の γ
    gamma_clean = all_weights_clean[..., 2]  # [L, N, T, J]
    gamma_occ = all_weights_occ[..., 2]      # [L, N, T, J]

    plt.figure(figsize=(8, 7))
    plt.boxplot(
        [gamma_clean.reshape(-1), gamma_occ.reshape(-1)],
        tick_labels=["Clean", "Occlusion"],
        showfliers=False,
        patch_artist=True,
    )
    plt.ylabel(r"Biomechanical stream weight $\gamma$")
    plt.title("Biomechanical stream weight: clean vs occlusion")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "gamma_clean_vs_occlusion.png", dpi=400)
    plt.savefig(outdir / "gamma_clean_vs_occlusion.pdf")
    plt.close()

    # 比較グラフを追加
    # occluded joint vs visible joint の γ
    occ_mask_layer = np.expand_dims(all_occ_masks, axis=0)  # [1, N, T, J]
    occ_mask_layer = np.repeat(occ_mask_layer, gamma_occ.shape[0], axis=0)  # [L, N, T, J]

    gamma_occluded = gamma_occ[occ_mask_layer]
    gamma_visible = gamma_occ[~occ_mask_layer]

    plt.figure(figsize=(9, 7))
    plt.boxplot(
        [gamma_occluded.reshape(-1), gamma_visible.reshape(-1)],
        tick_labels=["Occluded joints", "Visible joints"],
        showfliers=False,
        patch_artist=True,
    )
    plt.ylabel(r"Biomechanical stream weight $\gamma$")
    plt.title("Biomechanical stream weight on occluded vs visible joints")
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(outdir / "gamma_occluded_vs_visible.png", dpi=400)
    plt.savefig(outdir / "gamma_occluded_vs_visible.pdf")
    plt.close()

    print("gamma clean mean:    ", gamma_clean.mean())
    print("gamma occlusion mean:", gamma_occ.mean())
    print("gamma occluded mean: ", gamma_occluded.mean())
    print("gamma visible mean:  ", gamma_visible.mean())

if __name__ == "__main__":
    main()