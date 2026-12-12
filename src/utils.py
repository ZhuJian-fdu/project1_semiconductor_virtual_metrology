"""Shared command-line and environment helpers."""
import argparse
import json
import os
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def config_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    return parser


def load_config(path):
    import yaml

    with path.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def environment():
    packages = {}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "xgboost", "joblib",
                 "matplotlib", "seaborn", "PyYAML", "pytest", "onnx", "onnxruntime"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    cpu = platform.processor() or platform.machine()
    try:
        with Path("/proc/cpuinfo").open(encoding="utf-8") as stream:
            cpu = next((line.split(":", 1)[1].strip() for line in stream
                        if line.startswith("model name")), cpu)
    except OSError:
        pass
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "cpu": cpu, "logical_cpus": os.cpu_count(), "packages": packages}
    if packages["torch"]:
        import torch

        result.update(cuda_build=torch.version.cuda, cuda_available=torch.cuda.is_available())
        if result["cuda_available"]:
            result["gpu"] = torch.cuda.get_device_name()
    return result
