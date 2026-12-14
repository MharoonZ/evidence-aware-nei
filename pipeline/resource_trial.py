"""Resource trial for the optional DeBERTa-v3-base alternative to the P07 baseline.

The requirements allow DeBERTa only if a trial shows the team's machines can
run it. This records what the current machine has and the resulting decision.
"""
from datetime import datetime, timezone
import ctypes
import importlib.util
import json
import os
import platform

from .store import atomic_write

REPORT = "artifacts/pipeline/deberta-resource-trial.json"
MIN_RAM_GB = 16


def total_ram_gb():
    try:
        if platform.system() == "Windows":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in
                    ("total", "available", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]
            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return round(status.total / 2 ** 30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1)
    except (AttributeError, OSError, ValueError):
        return None


def run_trial(root):
    torch = importlib.util.find_spec("torch") is not None
    transformers = importlib.util.find_spec("transformers") is not None
    gpu = False
    if torch:
        import torch as torch_module
        gpu = bool(torch_module.cuda.is_available())
    ram = total_ram_gb()
    reasons = []
    if not torch:
        reasons.append("PyTorch is not installed")
    if not transformers:
        reasons.append("the transformers library is not installed")
    if not gpu:
        reasons.append("no CUDA GPU is available")
    if ram is not None and ram < MIN_RAM_GB:
        reasons.append(f"{ram} GB of memory is below the {MIN_RAM_GB} GB needed for CPU fine-tuning")
    feasible = torch and transformers and (gpu or (ram or 0) >= MIN_RAM_GB)
    report = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "microsoft/deberta-v3-base (about 184 million parameters)",
        "machine": {"system": platform.system(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
                    "ram_gb": ram, "cuda_gpu": gpu, "torch_installed": torch, "transformers_installed": transformers},
        "feasible": bool(feasible), "reasons": reasons,
        "decision": ("The machine could run the optional DeBERTa alternative. It is not part of this delivery; "
                     "the reported results use the CPU baseline.") if feasible else
                    "DeBERTa is not feasible on this machine. The project uses the CPU TF-IDF + logistic regression "
                    "baseline, as the requirements allow.",
    }
    atomic_write(root / REPORT, json.dumps(report, indent=1).encode("utf-8"))
    return report
