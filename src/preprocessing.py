"""Group-safe partitioning and train-fitted feature transformations."""
from pathlib import Path

import numpy as np

from .dataset import read_data
from .feature_engineering import PROXY_NAMES, STATISTICS, rotation_proxies, summarize
from .utils import write_json


def assign_splits(metadata, config):
    """Prioritize official test IDs, then official validation IDs, over training IDs."""
    result = metadata.copy()
    group = config["group_column"]
    labeled = result.target.notna()
    official = result.official_split
    ids = result[group]
    test_groups = set(ids[official.eq("test")])
    val_groups = set(ids[official.eq("validation")])
    result["split"] = "excluded"
    test = official.eq("test")
    validation = official.eq("validation") & ~ids.isin(test_groups)
    train = official.eq("training") & ~ids.isin(val_groups | test_groups) & labeled
    if config.get("chronological_holdout"):
        result.loc[:, "split"] = chronological_splits(result, train, config)
        return result
    result.loc[test, "split"] = "official_test"
    result.loc[validation, "split"] = "official_validation"
    result.loc[validation & ids.isin(ids[validation & labeled]), "split"] = "val"
    result.loc[train, "split"] = "train"
    groups = np.array(sorted(set(ids[train])), dtype=object)
    groups = np.random.default_rng(config["split_seed"]).permutation(groups)
    needs_val = not (validation & labeled).any()
    needs_test = not test.any() or not labeled[test].all()
    count = max(1, int(np.ceil(len(groups) * config["holdout_fraction"])))
    if len(groups) <= count * (needs_test + needs_val):
        raise ValueError("Insufficient disjoint labeled wafer groups for evaluation")
    for required, name in [(needs_test, "internal_test"), (needs_val, "val")]:
        if required:
            result.loc[train & ids.isin(groups[:count]), "split"] = name
            groups = groups[count:]
    if not result.split.eq("train").any():
        raise ValueError("No eligible labeled training trajectories")
    active = result[result.split.ne("excluded")]
    if active.groupby(group).split.nunique().gt(1).any():
        raise ValueError("Wafer groups cross effective splits")
    return result


def chronological_splits(metadata, eligible, config):
    """Use one verified machine clock, holding out later whole wafers."""
    import pandas as pd

    population = metadata.loc[eligible].copy()
    if population.machine.nunique() != 1 or not population.machine_count.eq(1).all():
        raise ValueError("Chronological holdout requires one populated machine clock")
    group = config["group_column"]
    population["end_time"] = population.start_time + population.duration
    intervals = population.groupby(group).agg(start=("start_time", "min"), end=("end_time", "max"))
    intervals = intervals.sort_values("start", kind="stable")
    count = max(1, int(np.ceil(len(intervals) * config["holdout_fraction"])))
    if len(intervals) <= 2 * count:
        raise ValueError("Insufficient chronological wafer groups")
    val_start = intervals.start.iloc[-2 * count]
    test_start = intervals.start.iloc[-count]
    partitions = {"train": intervals.end.lt(val_start),
                  "val": intervals.start.ge(val_start) & intervals.end.lt(test_start),
                  "internal_test": intervals.start.ge(test_start)}
    split = pd.Series("excluded", index=metadata.index)
    for name, use in partitions.items():
        if not use.any():
            raise ValueError(f"No nonoverlapping chronological wafers for {name}")
        split.loc[eligible & metadata[group].isin(intervals.index[use])] = name
    return split


def fit_sensor_transform(samples, config):
    """Fit numeric screening/imputation and categorical vocabularies on training rows."""
    keys = config["sample_id_columns"]
    categorical = config["categorical_columns"]
    denied = {*keys, config["time_column"], config["target_column"], *config["exclude_columns"]}
    stage = config.get("stage_column")
    if stage in categorical:
        denied.discard(stage)
    available = list(samples[0].columns)
    requested = config["feature_columns"]
    if requested == "auto":
        requested = [name for name in available if name not in denied]
    if len(set(requested)) != len(requested) or any(name in denied or name not in available for name in requested):
        raise ValueError("Invalid feature_columns, check identifiers, excluded columns and schema")
    numeric, categories, dropped = {}, {}, []
    for name in requested:
        joined = np.concatenate([sample[name].dropna().to_numpy() for sample in samples])
        if name in categorical:
            values = sorted(set(map(str, joined)))
            if values:
                categories[name] = values
            else:
                dropped.append(name)
        else:
            try:
                values = joined.astype(float)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Declare nonnumeric field {name} as categorical or exclude it") from exc
            values = values[np.isfinite(values)]
            if len(values) and values.min() != values.max():
                numeric[name] = float(np.median(values))
            else:
                dropped.append(name)
    if not numeric and not categories:
        raise ValueError("No usable training sensor features")
    return {"numeric": list(numeric), "medians": numeric, "categories": categories,
            "dropped": dropped, "time_column": config["time_column"],
            "length": config["sequence_length"], "physics": config.get("physics_proxies", {})}


def raw_features(frame, state):
    """Build aligned raw feature views from a cleaned, time-sorted trajectory."""
    time = frame[state["time_column"]].to_numpy(dtype=float)
    if len(time) == 0 or state["length"] < 4:
        raise ValueError("Need a trajectory and sequence length >= 4")
    time = time - time[0]
    grid = np.linspace(0, time[-1], state["length"])
    numerical = state["numeric"]
    continuous = frame[numerical].to_numpy(dtype=float)
    continuous = np.where(np.isfinite(continuous), continuous,
                          np.array([state["medians"][name] for name in numerical]))
    # Reduce tied timestamps to the last observed row for interpolation only.
    last = np.r_[time[:-1] != time[1:], True]
    selected = np.searchsorted(time, grid, side="right") - 1
    sequence = [np.interp(grid, time[last], col[last]) for col in continuous.T]
    seq_names = list(numerical)
    table = list(summarize(continuous, time).ravel())
    tab_names = [f"{name}__{stat}" for name in numerical for stat in STATISTICS]
    for name, vocabulary in state["categories"].items():
        values = frame[name].fillna("").astype(str).to_numpy()
        known = np.isin(values, vocabulary)
        encoded = [(values == value, f"{name}__value={value}") for value in vocabulary]
        encoded.append((~known, f"{name}__unknown"))
        for indicator, feature in encoded:
            table.append(indicator.mean())
            sequence.append(indicator[selected])
            seq_names.append(feature)
            tab_names.append(feature)
    for value, name in [(time[-1], "duration"), (len(time), "sequence_length")]:
        table.append(value)
        sequence.append(np.full(len(grid), value))
        tab_names.append(name)
        seq_names.append(name)
    proxies = rotation_proxies(continuous, numerical, state["physics"])
    return (np.array(table), np.column_stack(sequence), proxies,
            tab_names, seq_names, PROXY_NAMES if len(proxies) else [])


def _scaler(features, axis):
    mean = features.mean(axis=axis, dtype=np.float64)
    scale = features.std(axis=axis, dtype=np.float64)
    return {"mean": mean.tolist(), "scale": np.where(scale > 1e-12, scale, 1).tolist()}


def _standardize(values, scaler):
    return ((values - scaler["mean"]) / scaler["scale"]).astype(np.float32)


def transform_sample(frame, state, view):
    """Reproduce the training transformation for one incoming wafer-stage."""
    tabular, sequence, proxies, *_ = raw_features(frame, state)
    values = {"tabular": tabular, "sequence": sequence,
              "physics": np.concatenate([tabular, proxies])}[view]
    return _standardize(values, state["scalers"][view])


def prepare(config, raw=None, stage=None):
    """Save aligned arrays, split audit and the fitted preprocessing contract."""
    raw = raw or read_data(config)
    metadata = assign_splits(raw.metadata, config)
    if config.get("max_train_target") is not None:
        excessive = metadata.split.eq("train") & metadata.target.gt(config["max_train_target"])
        metadata.loc[excessive, "split"] = "excluded"
    keep = metadata.split.ne("excluded")
    if stage is not None:
        keep &= metadata[config["stage_column"]].eq(stage)
    samples = [raw.samples[i] for i in metadata.index[keep]]
    excluded = metadata.loc[~keep]
    metadata = metadata.loc[keep].reset_index(drop=True)
    train = metadata.split.eq("train").to_numpy()
    if not train.any() or not metadata.split.eq("val").any():
        raise ValueError(f"Selected data lack labeled train or validation samples: stage={stage}")
    state = fit_sensor_transform([sample for sample, use in zip(samples, train) if use], config)
    transformed = [raw_features(sample, state) for sample in samples]
    tabular, sequence, proxies, names, channels, proxy_names = zip(*transformed)
    arrays = {"tabular": np.stack(tabular), "sequence": np.stack(sequence),
              "physics": np.column_stack([np.stack(tabular), np.stack(proxies)])}
    state["feature_order"] = {"tabular": names[0], "sequence": channels[0],
                              "physics": names[0] + proxy_names[0]}
    state["scalers"] = {name: _scaler(values[train], (0, 1) if name == "sequence" else 0)
                        for name, values in arrays.items()}
    # Keep discrete sequence indicators binary and standardize continuous channels only.
    scaler = state["scalers"]["sequence"]
    for index in range(len(state["numeric"]), len(channels[0]) - 2):
        scaler["mean"][index], scaler["scale"][index] = 0, 1
    root = Path(config["processed_dir"])
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "features.npz", **{
        name: _standardize(values, state["scalers"][name]) for name, values in arrays.items()})
    metadata.to_csv(root / "samples.csv", index=False)
    excluded.to_csv(root / "excluded_samples.csv", index=False)
    raw.files.to_csv(root / "raw_manifest.csv", index=False)
    write_json(root / "preprocessing.json", state)
    write_json(root / "split_audit.json", {"official_wafer_overlap": raw.overlap,
               "ignored_samples": int((~keep).sum()),
               "official_counts": raw.metadata.official_split.value_counts().to_dict(),
               "effective_counts": metadata.split.value_counts().to_dict(), "stage_filter": stage})
    return metadata
