"""ZONOS3-Small's language model with its experts on the SSD.

Of 61 B parameters, 57 B are experts: 47 layers of 256, each token using 8 per layer. The dense part stays in memory;
the experts a pass routes to are read from the NVFP4 file, which the operating system keeps in free memory as it can.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from zonos3 import safetensors
from zonos3.config import ModelConfig
from zonos3.refcomp import rope_table

from ..hardware import cores
from . import kernels
from .space.portable_lm import PortableLM

EXPERTS = "lm_experts_nvfp4.safetensors"
WORKERS = min(16, cores())  # each reads an expert and applies it


class ExpertFile:
    """Single experts of the NVFP4 file, by explicit reads: page faults of a memory map are far slower on Windows."""

    def __init__(self, path: Path):
        self.path = path
        with path.open("rb") as file:
            size = int.from_bytes(file.read(8), "little")
            header = json.loads(file.read(size))
        header.pop("__metadata__", None)
        self.tensors = {k: (8 + size + v["data_offsets"][0], v["shape"]) for k, v in header.items()}
        self.local = threading.local()

    def _read(self, name: str, expert: int) -> np.ndarray:
        if not hasattr(self.local, "file"):
            self.local.file = open(self.path, "rb", buffering=0)  # noqa: SIM115  (one per thread, for its lifetime)
        start, (_, rows, columns) = self.tensors[name]
        out = np.empty((rows, columns), np.uint8)
        self.local.file.seek(start + expert * rows * columns)
        view = memoryview(out).cast("B")
        while view:
            count = self.local.file.readinto(view)
            if not count:
                raise RuntimeError(f"{self.path.name} is cut short")
            view = view[count:]
        return out

    def expert(self, layer: str, expert: int) -> list[np.ndarray]:
        return [self._read(f"{layer}{matrix}.{part}", expert) for matrix in ("w13", "w2") for part in ("packed", "block_scale")]

    def global_scales(self) -> dict[str, torch.Tensor]:
        out = {}
        with self.path.open("rb") as file:
            for name, (start, shape) in self.tensors.items():
                if name.endswith("global_scale"):
                    file.seek(start)
                    out[name] = torch.frombuffer(bytearray(file.read(4 * shape[0])), dtype=torch.float32)
        return out


class OffloadLM(PortableLM):
    @classmethod
    def load(cls, artifact: str | Path, device: str | torch.device) -> OffloadLM:
        artifact = Path(artifact)
        cfg = ModelConfig.from_params(json.loads((artifact / "config.json").read_text())["model"])
        file = ExpertFile(artifact / EXPERTS)
        weights = {"table.rope": rope_table(cfg.head_dim, cfg.max_seqlen, cfg.rope_theta), **file.global_scales()}
        with safetensors.open(artifact / "lm_dense.safetensors") as dense:
            for key in dense.keys():
                weights[key] = dense.read(key).contiguous()
        return cls(cfg, weights, file)

    def __init__(self, cfg: ModelConfig, weights: dict[str, torch.Tensor], file: ExpertFile):
        super().__init__(cfg, weights)
        self.file = file
        self.scales = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().numpy()
        self.workers = ThreadPoolExecutor(WORKERS, thread_name_prefix="experts")

    def _experts(self, p: str, x: torch.Tensor) -> torch.Tensor:
        cfg, w = self.cfg, self.w
        latent, top = cfg.routed_dim, cfg.moe_router_topk
        raw = F.linear(x, w[p + "ffn_in"])
        logits = raw[:, latent:].float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + cfg.norm_eps)
        ids = torch.topk(logits - w[p + "router_bias"], top, dim=-1).indices
        scores = torch.softmax(logits.gather(1, ids), dim=-1)
        inputs = raw[:, :latent].float().numpy()
        scale13, scale2 = w[p + "w13.global_scale"], w[p + "w2.global_scale"]
        routed = ids.numpy()

        def run(expert: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            rows, slot = np.nonzero(routed == expert)
            data = self.file.expert(p, expert)
            y = kernels.expert(data, self.scales, scale13[expert].item(), scale2[expert].item(), inputs[rows])
            return torch.from_numpy(rows), torch.from_numpy(slot), torch.from_numpy(y)

        out = torch.zeros(x.shape[0], latent)
        for rows, slot, y in self.workers.map(run, np.unique(routed).tolist()):
            out.index_add_(0, rows, y * scores[rows, slot, None])
        return F.linear(out.to(torch.bfloat16), w[p + "latent_up"])
