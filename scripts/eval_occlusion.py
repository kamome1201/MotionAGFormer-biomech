import os
import sys
import argparse
import random
from typing import Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader

from train import get_bone_lengths, enforce_bone_length
from data.reader.h36m import DataReaderH36M
from data.reader.motion_dataset import MotionDataset3D
from loss.pose3d import mpjpe as calculate_mpjpe
from loss.pose3d import p_mpjpe as calculate_p_mpjpe
from loss.pose3d import acc_error as calculate_acc_err
from utils.data import flip_data
from utils.learning import load_model
from utils.tools import get_config, set_random_seed


# train.py に合わせた bone 定義
BONES = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16),
]


def get_bone_lengths(x: torch.Tensor, bones=BONES) -> torch.Tensor:
    """
    x: (B, T, J, 3)
    return: (B, n_bones)
    各サンプルの時間平均骨長
    """
    lengths = []
    for p, c in bones:
        v = x[:, :, c, :] - x[:, :, p, :]
        l = torch.norm(v, dim=-1).mean(dim=1)   # (B,)
        lengths.append(l)
    return torch.stack(lengths, dim=-1)         # (B, n_bones)


def enforce_bone_length(x: torch.Tensor, target_lengths: torch.Tensor, bones=BONES) -> torch.Tensor:
    """
    x: (B, T, J, 3)
    target_lengths: (B, n_bones)
    """
    x_new = x.clone()
    for bone_idx, (p, c) in enumerate(bones):
        parent = x_new[:, :, p, :]
        child = x_new[:, :, c, :]
        v = child - parent
        v_norm = v / (torch.norm(v, dim=-1, keepdim=True) + 1e-8)
        L = target_lengths[:, bone_idx].view(-1, 1, 1)
        x_new[:, :, c, :] = parent + v_norm * L
    return x_new


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--checkpoint-file", type=str, default="best_epoch.pth.tr")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-cpus", type=int, default=8)

    parser.add_argument(
        "--mask-mode",
        type=str,
        default="window",
        choices=["random", "joint", "window"],
        help="occlusion mode"
    )
    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.2,
        help="ratio of joints to occlude"
    )
    parser.add_argument(
        "--window-len",
        type=int,
        default=30,
        help="temporal window length for window masking"
    )

    parser.add_argument("--use_motion_fusion", action="store_true")
    parser.add_argument("--use_rwkv_temporal", action="store_true")
    parser.add_argument("--use_hard_constraint", action="store_true")
    return parser.parse_args()


def apply_occlusion(
    x: torch.Tensor,
    mask_mode: str = "window",
    mask_ratio: float = 0.2,
    window_len: int = 30,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    x: [B, T, J, C]
    return:
        x_occ: masked input
        occ_mask: [B, T, J] bool, True means occluded
    """
    B, T, J, C = x.shape
    x_occ = x.clone()
    occ_mask = torch.zeros((B, T, J), dtype=torch.bool, device=x.device)

    n_mask_joints = max(1, int(round(J * mask_ratio)))

    for b in range(B):
        if mask_mode == "random":
            rand_mask = torch.rand((T, J), device=x.device) < mask_ratio
            occ_mask[b] = rand_mask

        elif mask_mode == "joint":
            joints = torch.randperm(J, device=x.device)[:n_mask_joints]
            occ_mask[b, :, joints] = True

        elif mask_mode == "window":
            joints = torch.randperm(J, device=x.device)[:n_mask_joints]
            start = random.randint(0, max(0, T - window_len))
            end = min(T, start + window_len)
            occ_mask[b, start:end, joints] = True

    # occluded joints を 0 でマスク
    x_occ[occ_mask] = 0.0
    return x_occ, occ_mask


def main():
    opts = parse_args()
    set_random_seed(opts.seed)

    args = get_config(opts.config)
    args.use_motion_fusion = opts.use_motion_fusion
    args.use_rwkv_temporal = opts.use_rwkv_temporal
    args.use_hard_constraint = opts.use_hard_constraint

    test_dataset = MotionDataset3D(args, args.subset_list, "test")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=opts.num_cpus,
        pin_memory=True,
    )

    datareader = DataReaderH36M(
        n_frames=args.n_frames,
        sample_stride=1,
        data_stride_train=args.n_frames // 3,
        data_stride_test=args.n_frames,
        dt_root="data/motion3d",
        dt_file=args.dt_file,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args)
    if torch.cuda.is_available():
        model = torch.nn.DataParallel(model)
    model.to(device)

    ckpt_path = os.path.join(opts.checkpoint, opts.checkpoint_file)
    checkpoint = torch.load(
        ckpt_path,
        map_location=lambda storage, loc: storage,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    results_all = []
    occ_all = []

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)

            # train.py と同じ root-relative GT
            if args.root_rel:
                y_eval = y - y[..., 0:1, :]
            else:
                y_eval = y.clone()
                y_eval[..., 2] = y_eval[..., 2] - y_eval[:, 0:1, 0:1, 2]

            target_lengths = get_bone_lengths(y_eval)

            x_occ, occ_mask = apply_occlusion(
                x,
                mask_mode=opts.mask_mode,
                mask_ratio=opts.mask_ratio,
                window_len=opts.window_len,
            )

            if args.flip:
                x_flip = flip_data(x_occ)

                pred_1 = model(x_occ)
                pred_flip = model(x_flip)
                pred_2 = flip_data(pred_flip)

                pred = (pred_1 + pred_2) / 2.0
            else:
                pred = model(x_occ)

            if args.use_hard_constraint:
                pred = enforce_bone_length(pred, target_lengths)

            if args.root_rel:
                pred[:, :, 0, :] = 0
            else:
                y_eval[:, 0, 0, 2] = 0

            results_all.append(pred.cpu().numpy())
            occ_all.append(occ_mask.cpu().numpy())

    results_all = np.concatenate(results_all, axis=0)
    occ_all = np.concatenate(occ_all, axis=0)

    # train.py の evaluate と同じ流儀で denormalize
    results_all = datareader.denormalize(results_all)

    _, split_id_test = datareader.get_split_id()
    factors = np.array(datareader.dt_dataset["test"]["2.5d_factor"])
    gts = np.array(datareader.dt_dataset["test"]["joints_2.5d_image"])

    factor_clips = factors[split_id_test]
    gt_clips = gts[split_id_test]

    if args.add_velocity:
        factor_clips = factor_clips[:, :-1]
        gt_clips = gt_clips[:, :-1]

    overall_mpjpe = []
    overall_pmpjpe = []
    overall_acc = []
    occ_mpjpe = []
    vis_mpjpe = []

    for idx in range(len(results_all)):
        factor = factor_clips[idx][:, None, None]
        gt = gt_clips[idx]
        pred = results_all[idx]

        pred = pred * factor

        # root-relative errors
        pred = pred - pred[:, 0:1, :]
        gt = gt - gt[:, 0:1, :]

        overall_mpjpe.append(calculate_mpjpe(pred, gt))
        overall_pmpjpe.append(calculate_p_mpjpe(pred, gt))
        overall_acc.append(calculate_acc_err(pred, gt))

        err = np.linalg.norm(pred - gt, axis=-1)   # [T, J]
        occ = occ_all[idx]                         # [T, J]
        vis = ~occ

        if occ.sum() > 0:
            occ_mpjpe.append(err[occ].mean())
        if vis.sum() > 0:
            vis_mpjpe.append(err[vis].mean())

    print("==== Occlusion Evaluation ====")
    print(f"checkpoint: {ckpt_path}")
    print(f"mask_mode: {opts.mask_mode}")
    print(f"mask_ratio: {opts.mask_ratio}")
    print(f"window_len: {opts.window_len}")
    print("--------------------------------")
    print(f"Overall MPJPE:          {np.mean(overall_mpjpe):.4f} mm")
    print(f"Overall P-MPJPE:        {np.mean(overall_pmpjpe):.4f} mm")
    print(f"Overall Acc. error:     {np.mean(overall_acc):.4f} mm/s^2")
    print(f"Occluded-joint MPJPE:   {np.mean(occ_mpjpe):.4f} mm")
    print(f"Visible-joint MPJPE:    {np.mean(vis_mpjpe):.4f} mm")


if __name__ == "__main__":
    main()