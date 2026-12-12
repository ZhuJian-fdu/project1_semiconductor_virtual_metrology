"""Predict, measure regression and benchmark inference on a common CPU."""
import re
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd

from .dataset import clean_trajectory, read_data
from .models import DEEP
from .preprocessing import transform_sample
from .trainer import load_model
from .utils import write_json


def regression_metrics(y, prediction):
    """Compute metrics on the published target scale."""
    errors = np.asarray(y, dtype=float) - prediction
    mse = float(np.mean(errors ** 2))
    total = float(np.sum((y - y.mean()) ** 2))
    return {"n": int(len(y)), "mae": float(np.mean(np.abs(errors))), "mse": mse,
            "rmse": mse ** 0.5, "r2": 1 - mse * len(y) / total if total else None}


def make_predictor(model, info, device="cpu"):
    """Return a NumPy prediction function including transfer and target inversion."""
    if info["name"] not in DEEP:
        return model.predict
    import torch

    mean, scale = info["target_scaler"]

    @torch.inference_mode()
    def predict(inputs):
        tensor = torch.from_numpy(np.ascontiguousarray(inputs)).to(device)
        return model(tensor).flatten().cpu().numpy() * scale + mean

    return predict


def _measure(function, repeats):
    for _ in range(5):
        function()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        function()
        elapsed.append(perf_counter() - start)
    return float(np.median(elapsed))


def complexity(model, info):
    """Estimate neural MACs from layer dimensions and record tree structure."""
    if info["name"] not in DEEP:
        trees = getattr(model, "estimators_", None)
        if trees is not None:
            return {"trees": len(trees), "max_tree_depth": max(tree.tree_.max_depth for tree in trees)}
        if info["name"] == "xgboost":
            dump = model.get_booster().get_dump()
            depth = max(len(re.match(r"^\t*", row).group()) for tree in dump for row in tree.splitlines())
            return {"trees": len(dump), "max_tree_depth": depth}
        coefficients = getattr(model, "coef_", getattr(model, "constant_", None))
        return {"parameters": int(np.size(coefficients) + hasattr(model, "intercept_"))}
    from torch import nn

    time_steps = info["shape"][-1] if info["name"] == "cnn1d" else info["shape"][0]
    macs = 0
    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            macs += layer.in_features * layer.out_features
        elif isinstance(layer, nn.Conv1d):
            macs += time_steps * layer.out_channels * layer.in_channels * layer.kernel_size[0]
        elif isinstance(layer, nn.MaxPool1d):
            time_steps //= layer.kernel_size
        elif isinstance(layer, nn.LSTM):
            macs += time_steps * 4 * layer.hidden_size * (layer.input_size + layer.hidden_size)
    return {"parameters": sum(parameter.numel() for parameter in model.parameters()), "macs": macs}


def evaluate(root, prepared, config, raw=None, device="cpu"):
    """Persist split and stage metrics, predictions, and matched-device measurements."""
    from threadpoolctl import threadpool_limits

    model, info, artifact = load_model(root, device)
    if info["data_fingerprint"] != prepared.fingerprint():
        raise ValueError("Checkpoint and prepared dataset fingerprints differ")
    if info["name"] not in DEEP and device != "cpu":
        raise ValueError("Classical inference supports CPU only")
    name = info["name"]
    keys = config["sample_id_columns"]
    stage = config.get("stage_column")
    view = info["view"]
    x = prepared.features(name, view)
    output = Path(config["output_dir"])
    for directory in ("metrics", "predictions"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    tag = f"{name}_{info['seed']}"
    predict = make_predictor(model, info, device)
    batch_size = min(config["inference_batch_size"], len(x))
    repeats = config["inference_repeats"]
    data = prepared.metadata
    split = "internal_test" if prepared.mask("internal_test").any() else "official_test"
    timing_rows = np.flatnonzero(prepared.mask(split))
    if len(timing_rows) == 0:
        timing_rows = np.flatnonzero(prepared.mask("val"))
    raw = raw or read_data(config)
    manifest = pd.read_csv(prepared.root / "raw_manifest.csv", dtype={"sha256": str})
    if not raw.files[["path", "sha256"]].equals(manifest[["path", "sha256"]]):
        raise ValueError("Raw files differ from the prepared manifest. Rebuild before evaluation.")
    raw_indices = {tuple(row): index for index, row in
                   enumerate(raw.metadata[[*keys, "official_split"]].itertuples(index=False, name=None))}
    sample_row = tuple(data.loc[timing_rows[0], [*keys, "official_split"]])
    frame = raw.raw_samples[raw_indices[sample_row]]

    def end_to_end():
        cleaned = clean_trajectory(frame, config["time_column"])
        features = transform_sample(cleaned, prepared.state, view)
        if name == "cnn1d":
            features = features.T
        return predict(features[None, ...])

    timed_batch = x[np.resize(timing_rows, batch_size)]
    timed_row = x[timing_rows[:1]]
    with threadpool_limits(config["threads"]):
        predictions = np.concatenate([predict(x[start:start + 256]) for start in range(0, len(x), 256)])
        single_s = _measure(lambda: predict(timed_row), repeats)
        batch_s = _measure(lambda: predict(timed_batch), repeats)
        end_s = _measure(end_to_end, repeats)
    results = []
    for label in data.split.unique():
        use = prepared.mask(label)
        if not use.any():
            continue
        subsets = [("all", use)]
        if stage in data:
            subsets.extend((str(value), use & data[stage].eq(value).to_numpy())
                           for value in sorted(data.loc[use, stage].unique()))
        for value, subset in subsets:
            results.append({"split": label, "stage": value,
                            **regression_metrics(prepared.y[subset], predictions[subset])})
    table = data[[*keys, "official_split", "split", "target"]].copy()
    table["prediction"] = predictions
    table["residual"] = table.target - table.prediction
    table.to_csv(output / "predictions" / f"{tag}.csv", index=False)
    test = table.loc[table.official_split.eq("test"), [*keys, "prediction"]]
    if len(test):
        test = test.rename(columns={"prediction": config["target_column"]})
        with ZipFile(output / "predictions" / f"{tag}_submission.zip", "w", ZIP_DEFLATED) as archive:
            archive.writestr("CMP-test-removalrate.csv", test.to_csv(index=False))
    summary = {"model": name, "seed": info["seed"], "quick": info["quick"],
               "training_seconds": info["training_seconds"], "training_device": info["training_device"],
               "inference_device": device, "latency_ms": single_s * 1000,
               "end_to_end_ms": end_s * 1000, "throughput_per_s": batch_size / batch_s,
               "batch_size": batch_size, "timing_repeats": repeats, "warmup_repeats": 5,
               "threads": config["threads"], "model_bytes": artifact.stat().st_size,
               **complexity(model, info), "scores": results}
    write_json(output / "metrics" / f"{tag}.json", summary)
    return summary
