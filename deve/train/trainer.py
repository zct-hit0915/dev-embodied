"""A compact trainer shared by all tutorial policies."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from deve.data import LeRobotAnyverseDataset
from deve.data.collators import robot_collate
from deve.train.checkpoint import save_checkpoint
from deve.train.distributed import cleanup_distributed, init_distributed_if_needed, is_main_process, resolve_device
from deve.train.optim import build_optimizer
from deve.utils.logging import JSONLLogger
from deve.utils.seed import set_seed


class SimpleTrainer:
    """Single-process trainer with optional AMP and checkpointing."""

    def __init__(self, model: torch.nn.Module, cfg: dict, device: str = "auto"):
        self.cfg = cfg
        self.train_cfg = cfg.get("train", {})
        self.device = resolve_device(device)
        self.dist = init_distributed_if_needed(self.device)
        self.model = model.to(self.device)
        if self.dist["distributed"]:
            ddp_kwargs = {"device_ids": [self.dist["local_rank"]]} if self.device.type == "cuda" else {}
            self.model = DDP(self.model, **ddp_kwargs)
        self.optimizer = build_optimizer(self.model, cfg)
        self.grad_clip = float(self.train_cfg.get("grad_clip", 1.0))
        self.mixed_precision = bool(self.train_cfg.get("mixed_precision", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.mixed_precision)
        self.save_dir = Path(self.train_cfg.get("save_dir", "outputs/debug"))
        self.logger = JSONLLogger(self.save_dir / "loss.jsonl")

    def fit(self, dataset: LeRobotAnyverseDataset, max_steps: int, batch_size: int | None = None, num_workers: int = 0) -> None:
        set_seed(int(self.cfg.get("seed", 42)))
        bs = int(batch_size or self.train_cfg.get("batch_size", 4))
        sampler = DistributedSampler(dataset, shuffle=True) if self.dist["distributed"] else None
        loader = DataLoader(
            dataset,
            batch_size=bs,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=robot_collate,
            drop_last=True,
        )
        step = 0
        log_every = int(self.train_cfg.get("log_every", 10))
        save_every = int(self.train_cfg.get("save_every", 1000))
        pbar = tqdm(total=max_steps, desc="train", dynamic_ncols=True, disable=not is_main_process())
        while step < max_steps:
            if sampler is not None:
                sampler.set_epoch(step)
            for batch in loader:
                if step >= max_steps:
                    break
                batch = self._to_device(batch)
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.mixed_precision):
                    out = self.model(batch)
                    loss = out["loss"]
                self.scaler.scale(loss).backward()
                if self.grad_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                step += 1
                pbar.update(1)
                if is_main_process() and (step % log_every == 0 or step == 1):
                    row = {"step": step, "loss": float(loss.detach().cpu())}
                    for k, v in out.items():
                        if k.endswith("loss") and torch.is_tensor(v):
                            row[k] = float(v.detach().cpu())
                    self.logger.log(row)
                    pbar.set_postfix(loss=f"{row['loss']:.4f}")
                if is_main_process() and save_every > 0 and step % save_every == 0:
                    save_checkpoint(self.save_dir / f"step_{step}.pt", self._raw_model(), self.optimizer, step, self.cfg)
        pbar.close()
        if is_main_process():
            save_checkpoint(self.save_dir / "last.pt", self._raw_model(), self.optimizer, step, self.cfg)
        cleanup_distributed()

    def _raw_model(self) -> torch.nn.Module:
        return self.model.module if hasattr(self.model, "module") else self.model

    def _to_device(self, batch: dict) -> dict:
        out = {}
        for k, v in batch.items():
            out[k] = v.to(self.device) if torch.is_tensor(v) else v
        return out
