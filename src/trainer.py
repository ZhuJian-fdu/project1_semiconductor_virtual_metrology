"""Checkpointed training for classical and neural regressors."""
from hashlib import file_digest
import json
from pathlib import Path
import random
from time import perf_counter

import numpy as np
import pandas as pd

from .models import DEEP, create_network
from .models.classical import create_regressor
from .utils import write_json


class PreparedData:
    """Expose cached features and metadata on a shared sample axis."""

    def __init__(self, config):
        self.root = Path(config["processed_dir"])
        columns = config["sample_id_columns"]
        if not (self.root / "samples.csv").is_file():
            raise FileNotFoundError(f"No prepared data in {self.root}. Run scripts/prepare_data.py.")
        self.metadata = pd.read_csv(self.root / "samples.csv", dtype={name: str for name in columns})
        self.state = json.loads((self.root / "preprocessing.json").read_text(encoding="utf-8"))
        self.y = self.metadata.target.to_numpy(dtype=np.float64)
        self.arrays = {}

    def features(self, name, view):
        if view not in self.arrays:
            with np.load(self.root / "features.npz") as archive:
                self.arrays[view] = archive[view]
        values = self.arrays[view]
        # CNN requires [N,F,T]; other sequence models use [N,T,F].
        return np.ascontiguousarray(values.transpose(0, 2, 1)) if name == "cnn1d" else values

    def mask(self, split):
        return self.metadata.split.eq(split).to_numpy() & np.isfinite(self.y)

    def fingerprint(self):
        from hashlib import sha256

        digest = sha256()
        for name in ("raw_manifest.csv", "samples.csv", "preprocessing.json"):
            with (self.root / name).open("rb") as stream:
                digest.update(file_digest(stream, "sha256").digest())
        return digest.hexdigest()


def training_device(requested):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this process")
    return device


def fit_network(name, x, y, train, val, config, seed, quick):
    """Optimize standardized MSE and retain weights with the lowest validation MSE."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    torch.set_num_threads(config["threads"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = training_device(config["device"])
    mean, scale = float(y[train].mean()), float(y[train].std()) or 1.0
    y = ((y - mean) / scale).astype(np.float32)
    model = create_network(name, x.shape[1:], config).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x[train]), torch.from_numpy(y[train])),
                        batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_x = torch.from_numpy(x[val]).to(device)
    val_y = torch.from_numpy(y[val]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    loss_fn = torch.nn.MSELoss()
    best, best_epoch, weights, history = float("inf"), 0, None, []
    for epoch in range(1, (min(2, config["epochs"]) if quick else config["epochs"]) + 1):
        model.train()
        loss_sum = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs).squeeze(1), targets)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(inputs)
        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(model(val_x).squeeze(1), val_y))
        train_loss = loss_sum / int(train.sum())
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError(f"Nonfinite loss for {name} at epoch {epoch}")
        history.append({"epoch": epoch, "train_mse": train_loss * scale ** 2,
                        "val_mse": val_loss * scale ** 2})
        print(f"{name}/{seed} epoch {epoch:03d} train_mse={history[-1]['train_mse']:.5g} "
              f"val_mse={history[-1]['val_mse']:.5g}", flush=True)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch - best_epoch >= config["early_stopping_patience"]:
            break
    return weights, history, [mean, scale], best_epoch, str(device)


def train_model(name, prepared, config, seed, quick=False, physics=False):
    """Fit one model using train/val masks and save portable inference artifacts."""
    view = "sequence" if name in ("cnn1d", "lstm") else "physics" if physics else "tabular"
    if physics and (view != "physics" or prepared.state["feature_order"]["physics"] ==
                    prepared.state["feature_order"]["tabular"]):
        raise ValueError("Physics ablation requires a tabular model and configured, usable proxy channels")
    x, y = prepared.features(name, view), prepared.y
    train, val = prepared.mask("train"), prepared.mask("val")
    if not train.any() or not val.any():
        raise ValueError("Prepared data must contain labeled train and validation samples")
    root = Path(config["output_dir"]) / "checkpoints" / name / str(seed)
    root.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    if name in DEEP:
        import torch

        weights, history, scale, epoch, device = fit_network(name, x, y, train, val, config, seed, quick)
        elapsed = perf_counter() - start
        torch.save(weights, root / "model.pt")
        pd.DataFrame(history).to_csv(root / "history.csv", index=False)
    else:
        import joblib
        from threadpoolctl import threadpool_limits

        model = create_regressor(name, config, seed, quick)
        with threadpool_limits(config["threads"]):
            model.fit(x[train], y[train])
        elapsed = perf_counter() - start
        joblib.dump(model, root / "model.joblib")
        scale, epoch, device = [0.0, 1.0], None, "cpu"
    write_json(root / "run.json",
               {"name": name, "config": config, "view": view, "shape": list(x.shape[1:]),
                "target_scaler": scale, "best_epoch": epoch, "training_device": device,
                "training_seconds": elapsed, "seed": seed, "quick": quick,
                "data_fingerprint": prepared.fingerprint()})
    write_json(root / "preprocessing.json", prepared.state)
    return root


def load_model(root, device="cpu"):
    """Load a locally trained checkpoint and reconstruct its initial architecture."""
    manifest = root / "run.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"No trained checkpoint in {root}. Run scripts/train.py or scripts/benchmark.py.")
    info = json.loads(manifest.read_text(encoding="utf-8"))
    if info["name"] in DEEP:
        import torch

        torch.set_num_threads(info["config"]["threads"])
        model = create_network(info["name"], info["shape"], info["config"])
        model.load_state_dict(torch.load(root / "model.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval(), info, root / "model.pt"
    import joblib

    path = root / "model.joblib"
    return joblib.load(path), info, path
