import os
import time
import argparse
import multiprocessing.pool as mpp
import multiprocessing as mp

import numpy as np
import torch
import torchmetrics
import prettytable
from tqdm import tqdm

from utils.config import Config
from tools.mask_convert import mask_save

# 只显式导入需要的接口（避免 train import * 造成不确定性）
from train import myTrain
from rscd.datasets import build_dataloader


def get_args():
    parser = argparse.ArgumentParser(description='Change detection of remote sensing images')
    parser.add_argument("-c", "--config", type=str, default="configs/cdlama.py")
    parser.add_argument("--ckpt", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser.parse_args()


def _strip_prefix_if_present(state_dict, prefix: str):
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def load_model_flexible(cfg, ckpt_path: str, device: torch.device):
    """
    1) 优先走 Lightning 的 load_from_checkpoint（适配你现在的 myTrain(cfg, ...) 接口）
    2) 若失败，fallback 到手动加载 state_dict（兼容 net-only/DP/Lightning）
    """
    # ---- try lightning ckpt ----
    try:
        model = myTrain.load_from_checkpoint(
            ckpt_path,
            cfg=cfg,
            map_location="cpu",
            strict=False,
        )
        model = model.to(device)
        model.eval()
        print(f"[load] load_from_checkpoint OK: {ckpt_path}")
        return model
    except Exception as e:
        print(f"[load] load_from_checkpoint failed, fallback to manual load. Reason: {repr(e)}")

    # ---- fallback manual load ----
    model = myTrain(cfg, log_dir=None)

    ckpt_obj = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt_obj["state_dict"] if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj else ckpt_obj

    # 常见前缀清理
    state_dict = _strip_prefix_if_present(state_dict, "module.")

    # Lightning ckpt 通常包含 net.xxx / adapter.xxx / stage_metrics.xxx
    has_net_prefix = any(k.startswith("net.") for k in state_dict.keys()) if isinstance(state_dict, dict) else False

    if has_net_prefix:
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[load] Loaded LightningModule state_dict from {ckpt_path}")
    else:
        # 只保存了 net 权重的情况
        sd = state_dict
        sd = _strip_prefix_if_present(sd, "net.")
        sd = _strip_prefix_if_present(sd, "model.")
        missing, unexpected = model.net.load_state_dict(sd, strict=False)
        print(f"[load] Loaded net-only state_dict from {ckpt_path}")

    if missing:
        print(f"[load] Missing keys (up to 20): {missing[:20]}")
    if unexpected:
        print(f"[load] Unexpected keys (up to 20): {unexpected[:20]}")

    model = model.to(device)
    model.eval()
    return model


def main():
    args = get_args()
    cfg = Config.fromfile(args.config)

    ckpt = args.ckpt or getattr(cfg, "test_ckpt_path", None)
    assert ckpt is not None, "ckpt path is None, please set --ckpt or cfg.test_ckpt_path"

    # 输出目录
    if args.output_dir:
        base_dir = args.output_dir
    else:
        base_dir = os.path.dirname(ckpt)
    os.makedirs(base_dir, exist_ok=True)

    masks_output_dir = os.path.join(base_dir, "mask_rgb")
    os.makedirs(masks_output_dir, exist_ok=True)

    # device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device = {device}")

    # load model
    model = load_model_flexible(cfg, ckpt, device)

    # metrics
    metric_cfg_1 = cfg.metric_cfg1
    metric_cfg_2 = cfg.metric_cfg2

    test_oa = torchmetrics.Accuracy(**metric_cfg_1).to(device)
    test_prec = torchmetrics.Precision(**metric_cfg_2).to(device)
    test_recall = torchmetrics.Recall(**metric_cfg_2).to(device)
    test_f1 = torchmetrics.F1Score(**metric_cfg_2).to(device)
    test_iou = torchmetrics.JaccardIndex(**metric_cfg_2).to(device)

    # dataloader
    test_loader = build_dataloader(cfg.dataset_config, mode="test")

    results = []

    with torch.no_grad():
        for batch in tqdm(test_loader):
            imgA = batch[0].to(device, non_blocking=True)
            imgB = batch[1].to(device, non_blocking=True)
            mask = batch[2].to(device, non_blocking=True)
            img_id = batch[3]

            raw_preds = model(imgA, imgB)

            # --- 统一推理逻辑（已删除 SARASNet / maskcd） ---
            if getattr(cfg, "argmax", False):
                # 多类 / 双通道
                if not torch.is_tensor(raw_preds):
                    raise TypeError("argmax=True expects tensor output, but got non-tensor output.")
                pred = raw_preds.argmax(dim=1)
            else:
                # 单通道二类
                if not torch.is_tensor(raw_preds):
                    raise TypeError("argmax=False expects single tensor output, but got non-tensor output.")
                if raw_preds.dim() == 4:
                    logits = raw_preds.squeeze(1)  # (B,H,W)
                elif raw_preds.dim() == 3:
                    logits = raw_preds
                else:
                    raise ValueError(f"Unexpected raw_preds shape: {tuple(raw_preds.shape)}")
                pred = logits > 0.5

            mask_metric = mask.long() if mask.dtype != torch.long else mask
            pred_metric = pred.long() if pred.dtype != torch.long else pred

            test_oa(pred_metric, mask_metric)
            test_iou(pred_metric, mask_metric)
            test_prec(pred_metric, mask_metric)
            test_f1(pred_metric, mask_metric)
            test_recall(pred_metric, mask_metric)

            # save masks
            bs = pred.shape[0]
            for i in range(bs):
                mask_real = mask_metric[i].detach().cpu().numpy()
                mask_pred = pred[i].detach().cpu().numpy()
                mask_name = str(img_id[i])
                results.append((mask_real, mask_pred, masks_output_dir, mask_name))

    # compute metrics
    metrics = [
        test_prec.compute(),
        test_recall.compute(),
        test_f1.compute(),
        test_iou.compute(),
    ]

    # num classes
    num_classes = int(metrics[0].shape[0]) if hasattr(metrics[0], "shape") else 2

    total_metrics = [
        float(test_oa.compute().detach().cpu()),
        float(metrics[0].detach().cpu().mean()),
        float(metrics[1].detach().cpu().mean()),
        float(metrics[2].detach().cpu().mean()),
        float(metrics[3].detach().cpu().mean()),
    ]

    # pretty table
    result_table = prettytable.PrettyTable()
    result_table.field_names = ["Class", "OA", "Precision", "Recall", "F1_Score", "IOU"]

    for i in range(num_classes):
        row = [i, "--"]
        for j in range(len(metrics)):
            row.append(np.round(float(metrics[j][i].detach().cpu()), 4))
        result_table.add_row(row)

    total = [np.round(v, 4) for v in total_metrics]
    total.insert(0, "total")
    result_table.add_row(total)

    print(result_table)

    # write result
    file_name = os.path.join(base_dir, "test_res.txt")
    with open(file_name, "a", encoding="utf-8") as f:
        current_time = time.strftime(f"%Y_%m_%d %H:%M:%S {getattr(cfg, 'net', 'model')}", time.localtime())
        f.write(current_time + "\n")
        f.write(str(result_table) + "\n")

    print(masks_output_dir)

    # write masks
    t0 = time.time()
    mpp.Pool(processes=mp.cpu_count()).map(mask_save, results)
    t1 = time.time()
    print(f"images writing spends: {t1 - t0:.3f} s")


if __name__ == "__main__":
    main()