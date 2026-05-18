import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.reader.motion_dataset import MotionDataset3D
from utils.learning import load_model
from utils.tools import get_config, set_random_seed

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# H36M 17-joint labels (train.py の data.const に合わせた想定)
H36M_JOINT_NAMES = [
    "Hip",        # 0
    "RHip",       # 1
    "RKnee",      # 2
    "RFoot",      # 3
    "LHip",       # 4
    "LKnee",      # 5
    "LFoot",      # 6
    "Spine",      # 7
    "Thorax",     # 8
    "Neck/Nose",  # 9
    "Head",       # 10
    "LShoulder",  # 11
    "LElbow",     # 12
    "LWrist",     # 13
    "RShoulder",  # 14
    "RElbow",     # 15
    "RWrist",     # 16
]

# 末端中心の軽量版
DEFAULT_OCCLUDED_JOINTS = [3, 6, 13, 16]  # RFoot, LFoot, LWrist, RWrist


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/h36m/MotionAGFormer-light.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.03, 0.05])
    parser.add_argument(
        "--occluded-joints",
        type=int,
        nargs="+",
        default=DEFAULT_OCCLUDED_JOINTS,
        help="Indices of joints to corrupt"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=5,
        help="Repeat each sigma with different random seeds"
    )
    parser.add_argument(
        "--root-rel",
        action="store_true",
        help="Force root-relative evaluation regardless of config"
    )
    
    parser.add_argument("--use_motion_fusion", action="store_true")
    
    return parser.parse_args()


def add_occlusion_noise(x, sigma, occ_joints):
    """
    x: [B, T, J, 2]
    sigma is assumed to match the normalized 2D coordinate scale used by the repo.
    """
    if sigma == 0.0:
        return x

    x_noisy = x.clone()
    noise = torch.randn_like(x_noisy) * sigma
    x_noisy[:, :, occ_joints, :2] += noise[:, :, occ_joints, :2]
    return x_noisy


def reduce_root_relative(y):
    return y - y[..., 0:1, :]


def evaluate_one_sigma(model, loader, device, sigma, occ_joints, root_rel):
    model.eval()

    overall_list = []
    occ_list = []
    vis_list = []

    with torch.no_grad():
        for x, y in tqdm(loader, leave=False):
            x = x.to(device)
            y = y.to(device)

            if root_rel:
                y = reduce_root_relative(y)
            else:
                y = y.clone()
                y[..., 2] = y[..., 2] - y[:, 0:1, 0:1, 2]

            x_noisy = add_occlusion_noise(x, sigma=sigma, occ_joints=occ_joints)

            pred = model(x_noisy)

            if root_rel:
                pred = reduce_root_relative(pred)
            else:
                pred = pred.clone()
                pred[..., 2] = pred[..., 2] - pred[:, 0:1, 0:1, 2]

            err = torch.norm(pred - y, dim=-1)  # [B, T, J]

            mask = torch.zeros_like(err, dtype=torch.bool)
            mask[:, :, occ_joints] = True

            overall = err.mean().item()
            occ = err[mask].mean().item()
            vis = err[~mask].mean().item()

            overall_list.append(overall)
            occ_list.append(occ)
            vis_list.append(vis)

    return {
        "overall_mpjpe": float(np.mean(overall_list)),
        "occluded_mpjpe": float(np.mean(occ_list)),
        "visible_mpjpe": float(np.mean(vis_list)),
    }


def load_checkpoint_model(args, device):
    cfg = get_config(args.config)

    if args.use_motion_fusion:
        cfg.use_motion_fusion = True

    # ------------------------------
    # train.py で CLI から後付けしていた項目を補完
    # ------------------------------
    if not hasattr(cfg, "use_motion_fusion"):
        cfg.use_motion_fusion = False
    if not hasattr(cfg, "use_rwkv_temporal"):
        cfg.use_rwkv_temporal = False
    if not hasattr(cfg, "use_hard_constraint"):
        cfg.use_hard_constraint = False

    if not hasattr(cfg, "lambda_lc"):
        cfg.lambda_lc = 0.0
    if not hasattr(cfg, "lambda_ls"):
        cfg.lambda_ls = 0.0
    if not hasattr(cfg, "lambda_lv"):
        cfg.lambda_lv = 0.0
    if not hasattr(cfg, "lambda_lg"):
        cfg.lambda_lg = 0.0
    if not hasattr(cfg, "lambda_a"):
        cfg.lambda_a = 0.0
    if not hasattr(cfg, "lambda_av"):
        cfg.lambda_av = 0.0
    if not hasattr(cfg, "lambda_ar"):
        cfg.lambda_ar = 0.0

    if args.root_rel:
        cfg.root_rel = True

    # checkpoint名から学習時設定を軽く復元
    ckpt_name = os.path.basename(os.path.dirname(args.checkpoint))

    if ("motionfusion" in ckpt_name) or ("3stream" in ckpt_name) or ("mf" in ckpt_name):
        cfg.use_motion_fusion = True
    if "rwkv" in ckpt_name:
        cfg.use_rwkv_temporal = True
    if "hard_gtbone" in ckpt_name:
        cfg.use_hard_constraint = True

    model = load_model(cfg)

    if torch.cuda.is_available() and str(device).startswith("cuda"):
        model = torch.nn.DataParallel(model)

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device)
    model.eval()

    return model, cfg


def main():
    args = parse_args()
    set_random_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model, cfg = load_checkpoint_model(args, device)

    dataset = MotionDataset3D(cfg, cfg.subset_list, "test")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    root_rel = bool(getattr(cfg, "root_rel", False) or args.root_rel)

    summary = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "root_rel": root_rel,
        "occluded_joints": args.occluded_joints,
        "occluded_joint_names": [H36M_JOINT_NAMES[i] for i in args.occluded_joints],
        "sigmas": args.sigmas,
        "trials": args.trials,
        "results": {}
    }

    for sigma in args.sigmas:
        per_trial = []
        print(f"\n=== sigma={sigma} ===")

        for trial in range(args.trials):
            set_random_seed(args.seed + trial)
            res = evaluate_one_sigma(
                model=model,
                loader=loader,
                device=device,
                sigma=sigma,
                occ_joints=args.occluded_joints,
                root_rel=root_rel,
            )
            per_trial.append(res)
            print(f"trial={trial}: {res}")

        keys = per_trial[0].keys()
        agg = {}
        for k in keys:
            vals = np.array([r[k] for r in per_trial], dtype=np.float64)
            agg[f"{k}_mean"] = float(vals.mean())
            agg[f"{k}_std"] = float(vals.std())

        summary["results"][str(sigma)] = {
            "trials": per_trial,
            "aggregate": agg,
        }

        print("aggregate:", agg)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()