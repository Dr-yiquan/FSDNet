import os
import sys
import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import torchmetrics
from pytorch_lightning import LightningModule, Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, TQDMProgressBar
from pytorch_lightning.loggers import TensorBoardLogger
from tqdm import tqdm

# 确保能找到 rscd 包
sys.path.append("rscd")

from rscd.models.build_model import build_model
from rscd.datasets import build_dataloader
from rscd.optimizers import build_optimizer
from rscd.losses import build_loss
from utils.config import Config


# -----------------------------
# Utils
# -----------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def strip_state_dict_prefix(state_dict: Dict[str, Any], prefix: str = "net.") -> Dict[str, Any]:
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def tensor_to_list(x: torch.Tensor) -> List[float]:
    x = x.detach().float().cpu()
    if x.dim() == 0:
        return [float(x)]
    return [float(v) for v in x.reshape(-1)]


def safe_mean(vals: List[float]) -> float:
    if len(vals) == 0:
        return 0.0
    return float(np.mean(vals))


def build_metric_collection(metric_cfg1: Dict[str, Any], metric_cfg2: Dict[str, Any]) -> torchmetrics.MetricCollection:
    """
    这里假设 cfg.metric_cfg1/2 与你原来一致（多类/二类的 torchmetrics 参数都走 cfg）
    """
    return torchmetrics.MetricCollection({
        "oa": torchmetrics.Accuracy(**metric_cfg1),
        "prec": torchmetrics.Precision(**metric_cfg2),
        "recall": torchmetrics.Recall(**metric_cfg2),
        "f1": torchmetrics.F1Score(**metric_cfg2),
        "iou": torchmetrics.JaccardIndex(**metric_cfg2),
    })


# -----------------------------
# Reporter: 输出到文件（结构化，不再依赖 prettytable）
# -----------------------------
class Reporter:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        ensure_dir(self.base_dir)

    def _jsonl_path(self, name: str) -> str:
        ensure_dir(os.path.join(self.base_dir, "metrics"))
        return os.path.join(self.base_dir, "metrics", f"{name}.jsonl")

    def _txt_path(self, name: str) -> str:
        ensure_dir(os.path.join(self.base_dir, "metrics"))
        return os.path.join(self.base_dir, "metrics", f"{name}.txt")

    def write_epoch_metrics(
        self,
        stage: str,
        epoch: int,
        total: Dict[str, float],
        per_class: Dict[str, List[float]],
        file_stem: str,
    ) -> None:
        record = {
            "stage": stage,
            "epoch": int(epoch),
            "total": {k: float(v) for k, v in total.items()},
            "per_class": {k: [float(x) for x in v] for k, v in per_class.items()},
        }

        # JSONL
        with open(self._jsonl_path(file_stem), "a", encoding="utf-8") as f:
            f.write(json_dumps(record) + "\n")

        # 简洁 TXT
        lines = []
        lines.append(f"[{stage}] epoch {epoch}")
        lines.append("total: " + ", ".join([f"{k}={v:.4f}" for k, v in total.items()]))
        for k, v in per_class.items():
            if len(v) >= 2:
                lines.append(f"{k}: class0={v[0]:.4f}, class1={v[1]:.4f}, mean={safe_mean(v):.4f}")
            else:
                lines.append(f"{k}: {v}")
        lines.append("")
        with open(self._txt_path(file_stem), "a", encoding="utf-8") as f:
            f.write("\n".join(lines))


def json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False)


# -----------------------------
# Prediction Adapter：仅保留 argmax / 单通道二类（删除 SARASNet / maskcd 分支）
# -----------------------------
@dataclass
class StepOutput:
    loss: torch.Tensor
    pred: torch.Tensor        # long/bool -> 最终会转 long 用于 metrics
    target: torch.Tensor      # long


class PredictionAdapter(nn.Module):
    def __init__(self, cfg, loss_fn: nn.Module):
        super().__init__()
        self.cfg = cfg
        self.loss_fn = loss_fn

    def forward(self, raw_preds: Any, mask: torch.Tensor, threshold: Optional[float]) -> StepOutput:
        target = mask.long() if mask.dtype != torch.long else mask

        # 多类（或2通道softmax）走 argmax
        if getattr(self.cfg, "argmax", False):
            loss = self.loss_fn(raw_preds, target)
            pred = raw_preds.argmax(dim=1).long()
            return StepOutput(loss=loss, pred=pred, target=target)

        # 单通道二类：threshold 可用于 test sweep（默认 0.5）
        thr = 0.5 if threshold is None else float(threshold)

        # 兼容 raw_preds 可能是 (B,1,H,W) 或 (B,H,W)
        if isinstance(raw_preds, (list, tuple)):
            raise TypeError("Binary mode expects a single tensor output, but got a tuple/list output.")
        logits = raw_preds.squeeze(1) if raw_preds.dim() == 4 else raw_preds  # -> (B,H,W)

        loss = self.loss_fn(logits, target)
        pred = (logits > thr)
        return StepOutput(loss=loss, pred=pred, target=target)


# -----------------------------
# 阈值扫描 Test 评估器（maskcd 删掉后仍可用于 binary threshold sweep；argmax 情况下建议只跑一次）
# -----------------------------
class ThresholdSweepEvaluator:
    def __init__(self, cfg, adapter: PredictionAdapter):
        self.cfg = cfg
        self.adapter = adapter
        self.best_change_f1: Dict[int, float] = {}

    @torch.inference_mode()
    def run(
        self,
        pl_module: LightningModule,
        test_loader,
        thresholds: List[Optional[float]],
        reporter: Optional[Reporter],
    ) -> List[float]:
        device = pl_module.device
        pl_module.net.eval()

        results_change_f1: List[float] = []

        for idx, thr in enumerate(thresholds):
            metrics = build_metric_collection(self.cfg.metric_cfg1, self.cfg.metric_cfg2).to(device)

            for batch in tqdm(test_loader, disable=not pl_module.trainer.is_global_zero):
                imgA = batch[0].to(device, non_blocking=True)
                imgB = batch[1].to(device, non_blocking=True)
                mask = batch[2].to(device, non_blocking=True)

                raw_preds = pl_module(imgA, imgB)
                out = self.adapter(raw_preds, mask, threshold=thr)

                pred_long = out.pred.long() if out.pred.dtype != torch.long else out.pred
                tgt_long = out.target.long() if out.target.dtype != torch.long else out.target
                metrics.update(pred_long, tgt_long)

            computed = metrics.compute()
            per_class = {
                "prec": tensor_to_list(computed["prec"]),
                "recall": tensor_to_list(computed["recall"]),
                "f1": tensor_to_list(computed["f1"]),
                "iou": tensor_to_list(computed["iou"]),
            }
            oa_list = tensor_to_list(computed["oa"])
            oa = oa_list[0] if len(oa_list) > 0 else 0.0

            total = {
                "oa": float(oa),
                "prec_mean": safe_mean(per_class["prec"]),
                "recall_mean": safe_mean(per_class["recall"]),
                "f1_mean": safe_mean(per_class["f1"]),
                "miou_mean": safe_mean(per_class["iou"]),
            }

            # change 类默认取 index=1（与你旧逻辑保持一致）
            change_f1 = per_class["f1"][1] if len(per_class["f1"]) > 1 else per_class["f1"][0]
            results_change_f1.append(float(change_f1))

            # “max metrics” 文件命名逻辑
            best = self.best_change_f1.get(idx, 0.0)
            if getattr(self.cfg, "argmax", False):
                stem = f"test_metrics_{idx}"
                if change_f1 > best:
                    self.best_change_f1[idx] = float(change_f1)
                    stem = f"test_max_metrics_{idx}"
            else:
                thr_str = "None" if thr is None else f"{thr:.1f}"
                stem = f"test_metrics_{idx}_{thr_str}"
                if change_f1 > best:
                    self.best_change_f1[idx] = float(change_f1)
                    stem = f"test_max_metrics_{idx}_{thr_str}"

            if reporter is not None and pl_module.trainer.is_global_zero:
                reporter.write_epoch_metrics(
                    stage="test",
                    epoch=int(pl_module.current_epoch),
                    total=total,
                    per_class=per_class,
                    file_stem=stem,
                )

        return results_change_f1


# -----------------------------
# LightningModule
# -----------------------------
class myTrain(LightningModule):
    def __init__(self, cfg, log_dir: Optional[str] = None):
        super().__init__()
        self.cfg = cfg
        self.log_dir = log_dir

        self.net = build_model(cfg.model_config)

        # load pretrained if provided
        if getattr(cfg, "pretrained_ckpt_path", None):
            self._load_pretrained(cfg.pretrained_ckpt_path)

        self.loss = build_loss(cfg.loss_config)

        # adapter + metrics
        self.adapter = PredictionAdapter(cfg, self.loss)
        self.stage_metrics = nn.ModuleDict()
        self.stage_metrics["tr"] = build_metric_collection(cfg.metric_cfg1, cfg.metric_cfg2)
        self.stage_metrics["val"] = build_metric_collection(cfg.metric_cfg1, cfg.metric_cfg2)

        # test sweep evaluator（在 val epoch_end 里用）
        self._test_loader = build_dataloader(cfg.dataset_config, mode="test")
        self._sweeper = ThresholdSweepEvaluator(cfg, self.adapter)

        # reporter
        base_dir = self.log_dir if self.log_dir else os.path.join("work_dirs", cfg.exp_name)
        self.reporter = Reporter(base_dir=base_dir)

    def _load_pretrained(self, ckpt_path: str) -> None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        state_dict = strip_state_dict_prefix(state_dict, prefix="net.")
        missing, unexpected = self.net.load_state_dict(state_dict, strict=False)
        print(f"Loaded pretrained weights from {ckpt_path}")
        if missing:
            print(f"[pretrained] Missing keys (up to 20): {missing[:20]}")
        if unexpected:
            print(f"[pretrained] Unexpected keys (up to 20): {unexpected[:20]}")

    def forward(self, x1, x2):
        return self.net(x1, x2)

    def configure_optimizers(self):
        optimizer, scheduler = build_optimizer(self.cfg.optimizer_config, self.net)
        if scheduler is None:
            return optimizer
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def train_dataloader(self):
        return build_dataloader(self.cfg.dataset_config, mode="train")

    def val_dataloader(self):
        return build_dataloader(self.cfg.dataset_config, mode="val")

    def _step(self, batch, stage: str) -> torch.Tensor:
        imgA, imgB, mask = batch[0], batch[1], batch[2]
        raw_preds = self(imgA, imgB)

        # 训练/验证：不扫阈值，binary 默认 0.5
        out = self.adapter(raw_preds, mask, threshold=None)

        pred_long = out.pred.long() if out.pred.dtype != torch.long else out.pred
        tgt_long = out.target.long() if out.target.dtype != torch.long else out.target

        self.stage_metrics[stage].update(pred_long, tgt_long)

        # 注意：stage 训练是 "tr"
        self.log(f"{stage}_loss", out.loss, on_step=(stage == "tr"), on_epoch=True, prog_bar=True)
        return out.loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "tr")

    def validation_step(self, batch, batch_idx):
        return self._step(batch, "val")

    def _flush_epoch_metrics(self, stage: str) -> Dict[str, float]:
        m = self.stage_metrics[stage].compute()
        self.stage_metrics[stage].reset()

        prec = tensor_to_list(m["prec"])
        recall = tensor_to_list(m["recall"])
        f1 = tensor_to_list(m["f1"])
        iou = tensor_to_list(m["iou"])
        oa_list = tensor_to_list(m["oa"])
        oa = oa_list[0] if len(oa_list) > 0 else 0.0

        per_class = {"prec": prec, "recall": recall, "f1": f1, "iou": iou}
        total = {
            f"{stage}_oa": float(oa),
            f"{stage}_prec": safe_mean(prec),
            f"{stage}_recall": safe_mean(recall),
            f"{stage}_f1": safe_mean(f1),
            f"{stage}_miou": safe_mean(iou),
        }

        for k, v in total.items():
            self.log(k, v, on_step=False, on_epoch=True, prog_bar=True)

        change_f1 = f1[1] if len(f1) > 1 else f1[0]
        self.log(f"{stage}_change_f1", change_f1, on_step=False, on_epoch=True, prog_bar=True)

        # 写文件（只在 global_zero）
        if getattr(self, "trainer", None) is None or self.trainer.is_global_zero:
            stem = "train_metrics" if stage == "tr" else "val_metrics"
            self.reporter.write_epoch_metrics(
                stage=stage,
                epoch=int(self.current_epoch),
                total={k.replace(f"{stage}_", ""): v for k, v in total.items()},
                per_class=per_class,
                file_stem=stem,
            )

        return {"change_f1": float(change_f1)}

    def on_train_epoch_end(self):
        self._flush_epoch_metrics("tr")

    def on_validation_epoch_end(self):
        self._flush_epoch_metrics("val")

        # 再做 test 阈值扫描（仅 global_zero，避免分布式重复）
        if getattr(self, "trainer", None) is not None and (not self.trainer.is_global_zero):
            return

        monitor_test = list(getattr(self.cfg, "monitor_test", []))
        if len(monitor_test) == 0:
            return

        # argmax 情况下：只跑一次 test，然后把同一个值 log 到所有 monitor_test key（避免重复跑浪费）
        if getattr(self.cfg, "argmax", False):
            thresholds = [None]
            change_f1_list = self._sweeper.run(
                pl_module=self,
                test_loader=self._test_loader,
                thresholds=thresholds,
                reporter=self.reporter,
            )
            v = float(change_f1_list[0]) if len(change_f1_list) > 0 else 0.0
            for key in monitor_test:
                self.log(key, v, on_step=False, on_epoch=True, prog_bar=True)
            return

        # binary 情况下：按旧逻辑扫阈值
        thresholds = [0.2 + 0.1 * i for i in range(len(monitor_test))]
        change_f1_list = self._sweeper.run(
            pl_module=self,
            test_loader=self._test_loader,
            thresholds=thresholds,
            reporter=self.reporter,
        )

        for idx, key in enumerate(monitor_test):
            if idx < len(change_f1_list):
                self.log(key, float(change_f1_list[idx]), on_step=False, on_epoch=True, prog_bar=True)


# -----------------------------
# CLI / Main
# -----------------------------
def get_args():
    parser = argparse.ArgumentParser(description="Remote Sensing Change Detection Training")
    parser.add_argument("-c", "--config", type=str, default=os.path.join("configs", "FSDNet.py"))
    return parser.parse_args()


def build_tb_logger(exp_name: str):
    """
    兼容你现有代码可能用到的 sub_dir 参数：如果当前 lightning 版本不支持，会自动降级
    """
    try:
        return TensorBoardLogger(
            save_dir="work_dirs",
            sub_dir="log",
            name=exp_name,
            default_hp_metric=False,
        )
    except TypeError:
        return TensorBoardLogger(
            save_dir="work_dirs",
            name=exp_name,
            default_hp_metric=False,
        )


if __name__ == "__main__":
    seed_everything(1234, workers=True)

    args = get_args()
    cfg = Config.fromfile(args.config)

    logger = build_tb_logger(cfg.exp_name)
    log_dir = os.path.dirname(logger.log_dir)

    model = myTrain(cfg, log_dir=log_dir)

    # callbacks
    pbar = TQDMProgressBar(refresh_rate=1)
    lr_monitor = LearningRateMonitor(logging_interval=getattr(cfg, "logging_interval", "epoch"))
    callbacks = [pbar, lr_monitor]

    # val checkpoint
    ckpt_cb_val = ModelCheckpoint(
        dirpath=f"{log_dir}/ckpts/val",
        filename="{" + cfg.monitor_val + ":.4f}" + "-{epoch:d}",
        monitor=cfg.monitor_val,
        mode="max",
        save_top_k=cfg.save_top_k,
        save_last=True,
    )
    callbacks.append(ckpt_cb_val)

    # test sweep checkpoints（监控 cfg.monitor_test 里每个 key）
    for m_test in cfg.monitor_test:
        ckpt_cb = ModelCheckpoint(
            dirpath=f"{log_dir}/ckpts/test/{m_test}",
            filename="{" + m_test + ":.4f}" + "-{epoch:d}",
            monitor=m_test,
            mode="max",
            save_top_k=cfg.save_top_k,
            save_last=True,
        )
        callbacks.append(ckpt_cb)

    # devices
    if torch.cuda.is_available():
        accelerator = "gpu"
        gpus = getattr(cfg, "gpus", None)
        if isinstance(gpus, (list, tuple)) and len(gpus) > 0:
            devices = list(gpus)
        elif isinstance(gpus, int) and gpus > 0:
            devices = gpus
        else:
            devices = 1
    else:
        accelerator = "cpu"
        devices = 1

    trainer = Trainer(
        max_epochs=cfg.epoch,
        callbacks=callbacks,
        logger=logger,
        enable_model_summary=True,
        accelerator=accelerator,
        devices=devices,
        num_sanity_val_steps=2,
        benchmark=True,
    )

    trainer.fit(model, ckpt_path=cfg.resume_ckpt_path)