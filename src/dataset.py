"""CSV adapter for wafer-stage trajectories and separate scalar labels."""
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

OFFICIAL = ("training", "validation", "test")


@dataclass
class RawData:
    samples: list
    metadata: pd.DataFrame
    files: pd.DataFrame
    missing: pd.DataFrame
    overlap: dict
    raw_samples: list


def read_data(config):
    """Load one official partition at a time, preserving source provenance and IDs."""
    root = Path(config["raw_dir"])
    keys = config["sample_id_columns"]
    time = config["time_column"]
    target = config["target_column"]
    group = config["group_column"]
    if group not in keys:
        raise ValueError("group_column must be a sample ID column")
    dtypes = {column: "string" for column in {*keys, *config["categorical_columns"]}}
    samples, rows, files, missing = [], [], [], []
    wafer_sets = {}
    raw_samples = []
    expected_columns = None
    for split in OFFICIAL:
        sensor_paths = sorted(root.glob(config["sensor_globs"][split]))
        label_paths = sorted(root.glob(config["label_globs"][split]))
        if split == "training" and not (sensor_paths and label_paths):
            raise FileNotFoundError(f"Missing training sensor CSVs or labels under {root}. See data/README.md.")
        labels = []
        for path in label_paths:
            frame = pd.read_csv(path, dtype=dtypes)
            labels.append(frame[[*keys, target]])
            files.append(_file_info(path, root, split, "labels", len(frame)))
        lookup = {}
        if labels:
            table = pd.concat(labels, ignore_index=True)
            table[target] = pd.to_numeric(table[target], errors="raise").astype(float)
            if table[keys].isna().any().any() or not np.isfinite(table[target]).all():
                raise ValueError(f"Invalid label keys or target in {split}")
            if table.duplicated(keys).any():
                raise ValueError(f"Repeated label keys in {split}, check archive copies and versions")
            lookup = table.set_index(keys)[target].to_dict()
        frames = []
        for path in sensor_paths:
            frame = pd.read_csv(path, dtype=dtypes)
            if target in frame or not set([*keys, time]).issubset(frame.columns):
                raise ValueError(f"Unexpected sensor schema in {path}")
            if expected_columns is None:
                expected_columns = set(frame.columns)
            if set(frame.columns) != expected_columns:
                raise ValueError(f"Sensor schema differs in {path}")
            files.append(_file_info(path, root, split, "sensors", len(frame)))
            if not frame.empty:
                frames.append(frame)
        if not frames:
            if lookup:
                raise ValueError(f"Found {split} labels without {split} sensor CSVs")
            continue
        frame = pd.concat(frames, ignore_index=True)
        del frames
        missing.extend({"split": split, "column": name, "missing": int(count)}
                       for name, count in frame.isna().sum().items())
        if frame[keys].isna().any().any():
            raise ValueError(f"Missing sample ID in {split}")
        frame[time] = pd.to_numeric(frame[time], errors="coerce")
        numeric = frame.select_dtypes(include="number").columns.difference([time])
        frame[numeric] = frame[numeric].astype("float32")
        wafer_sets[split] = set(frame[group])
        found = set()
        for identifier, trajectory in frame.groupby(keys, sort=True):
            identifier = identifier if isinstance(identifier, tuple) else (identifier,)
            lookup_key = identifier if len(keys) > 1 else identifier[0]
            found.add(lookup_key)
            unique = trajectory.drop_duplicates()
            cleaned = clean_trajectory(unique, time)
            raw_samples.append(trajectory.reset_index(drop=True))
            if cleaned.empty:
                raise ValueError(f"No valid timestamps for {split} {identifier}")
            machine = config.get("machine_column")
            machines = sorted(cleaned[machine].dropna().unique()) if machine in cleaned else []
            rows.append(dict(zip(keys, identifier), official_split=split,
                             target=lookup.get(lookup_key, np.nan), raw_length=len(trajectory),
                             length=len(cleaned), duplicates=len(trajectory) - len(unique),
                             invalid_time=len(unique) - len(cleaned),
                             duration=float(cleaned[time].iloc[-1] - cleaned[time].iloc[0]),
                             start_time=float(cleaned[time].iloc[0]), machine="|".join(machines),
                             machine_count=len(machines), tied_times=int(cleaned[time].duplicated().sum()),
                             max_time_gap=float(cleaned[time].diff().max()) if len(cleaned) > 1 else 0.0))
            samples.append(cleaned.reset_index(drop=True))
        orphaned = set(lookup) - found
        if orphaned:
            raise ValueError(f"{split} has {len(orphaned)} label keys without a sensor sample")
    overlap = {f"{a}/{b}": sorted(wafer_sets.get(a, set()) & wafer_sets.get(b, set()))
               for i, a in enumerate(OFFICIAL) for b in OFFICIAL[i + 1:]}
    return RawData(samples, pd.DataFrame(rows), pd.DataFrame(files), pd.DataFrame(missing), overlap, raw_samples)


def clean_trajectory(frame, time):
    """Deduplicate and sort one trajectory, retaining nonidentical timestamp ties."""
    frame = frame.drop_duplicates().copy()
    frame[time] = pd.to_numeric(frame[time], errors="coerce")
    return frame.loc[np.isfinite(frame[time])].sort_values(time, kind="stable")


def _file_info(path, root, split, kind, count):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(root).as_posix(), "split": split, "kind": kind,
            "bytes": path.stat().st_size, "rows": count, "sha256": digest}
