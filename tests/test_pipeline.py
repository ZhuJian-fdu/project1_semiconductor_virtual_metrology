"""Small fixtures exercise mechanics without producing research results."""
from contextlib import nullcontext
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from src.dataset import read_data
from scripts.download_data import extract
from src.evaluator import evaluate, make_predictor, regression_metrics
from src.models import DEEP, create_network
from src.preprocessing import assign_splits, prepare, transform_sample
from src.trainer import PreparedData, load_model, train_model, training_device
from src.utils import ROOT, load_config


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.config = load_config(ROOT / "configs/default.yaml")
        self.config.update(raw_dir=str(self.temp), processed_dir=str(self.temp / "processed"),
                           output_dir=str(self.temp / "output"), sequence_length=8, device="cpu",
                           threads=1)
        self.write_partition("training", range(12))
        self.write_partition("validation", [10, 12, 13], labels=True)
        self.write_partition("test", [11, 14], labels=False)

    def write_partition(self, split, wafer_ids, labels=True):
        rows, outputs = [], []
        for wafer in wafer_ids:
            for stage in ("A", "B"):
                for timestamp in (12, 10, 11, 11):
                    rows.append({"WAFER_ID": f"{wafer:03d}", "STAGE": stage, "TIMESTAMP": timestamp,
                                 "PRESSURIZED_CHAMBER_PRESSURE": wafer * 2 + timestamp,
                                 "WAFER_ROTATION": None if timestamp == 11 else timestamp * 2,
                                 "STAGE_ROTATION": timestamp - wafer, "MACHINE_ID": "1" if wafer < 10 else "2",
                                 "DRESSING_WATER_STATUS": int(timestamp >= 11), "CONSTANT": 4})
                outputs.append({"WAFER_ID": f"{wafer:03d}", "STAGE": stage,
                                "AVG_REMOVAL_RATE": 100 + wafer + (stage == "B")})
        pd.DataFrame(rows).to_csv(self.temp / f"CMP-{split}-000.csv", index=False)
        if labels:
            pd.DataFrame(outputs).to_csv(self.temp / f"CMP-{split}-removalrate.csv", index=False)

    def test_official_overlap_and_internal_holdout(self):
        raw = read_data(self.config)
        self.assertEqual(raw.overlap["training/test"], ["011"])
        self.assertEqual(raw.overlap["training/validation"], ["010"])
        self.assertTrue(raw.metadata.duplicates.eq(1).all())
        assigned = assign_splits(raw.metadata, self.config)
        self.assertEqual(set(assigned.loc[assigned.split.eq("excluded"), "WAFER_ID"]), {"010", "011"})
        self.assertEqual(set(assigned.loc[assigned.split.eq("official_test"), "WAFER_ID"]), {"011", "014"})
        self.assertTrue(assigned.split.eq("internal_test").any())

    def test_label_key_validation(self):
        path = self.temp / "CMP-training-removalrate.csv"
        labels = pd.read_csv(path)
        pd.concat([labels, labels.head(1)]).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "Repeated label"):
            read_data(self.config)

    def test_features_use_training_median_and_aligned_samples(self):
        raw = read_data(self.config)
        metadata = prepare(self.config, raw)
        prepared = PreparedData(self.config)
        self.assertEqual(list(prepared.metadata.WAFER_ID), list(metadata.WAFER_ID))
        self.assertEqual(prepared.state["dropped"], ["CONSTANT"])
        self.assertEqual(prepared.state["categories"]["MACHINE_ID"], ["1"])
        expected = np.concatenate([frame["PRESSURIZED_CHAMBER_PRESSURE"] for frame, split in
                                   zip(raw.samples, assign_splits(raw.metadata, self.config).split)
                                   if split == "train"])
        self.assertEqual(prepared.state["medians"]["PRESSURIZED_CHAMBER_PRESSURE"], np.median(expected))
        seq = prepared.features("lstm", "sequence")
        tab = prepared.features("mlp", "tabular")
        physics = prepared.features("mlp", "physics")
        self.assertEqual(seq.shape[:2], (len(metadata), 8))
        self.assertEqual(tab.shape[1] + 3, physics.shape[1])
        index = prepared.state["feature_order"]["sequence"].index("DRESSING_WATER_STATUS__value=1")
        self.assertEqual(set(np.unique(seq[:, :, index])), {0, 1})
        row = metadata.iloc[0]
        raw_index = raw.metadata.index[(raw.metadata.WAFER_ID == row.WAFER_ID) &
                                       (raw.metadata.STAGE == row.STAGE) &
                                       (raw.metadata.official_split == row.official_split)][0]
        np.testing.assert_array_equal(tab[0], transform_sample(raw.samples[raw_index], prepared.state, "tabular"))

    def test_partially_labeled_validation_stays_grouped(self):
        raw = read_data(self.config)
        metadata = raw.metadata.copy()
        rows = metadata.official_split.eq("validation") & metadata.STAGE.eq("B")
        metadata.loc[rows, "target"] = np.nan
        split = assign_splits(metadata, self.config)
        self.assertTrue(split.loc[rows, "split"].eq("val").all())

    def test_checkpoint_reload_for_each_neural_model(self):
        prepare(self.config)
        prepared = PreparedData(self.config)
        for name in DEEP:
            with self.subTest(name=name):
                root = train_model(name, prepared, self.config, seed=42, quick=True)
                model, info, _ = load_model(root)
                x = prepared.features(name, info["view"])
                prediction = make_predictor(model, info)(x[:3])
                self.assertEqual(prediction.shape, (3,))
                self.assertTrue(np.isfinite(prediction).all())
                self.assertIn(info["best_epoch"], (1, 2))
                self.assertEqual(info["data_fingerprint"], prepared.fingerprint())

    def test_official_test_labels_remove_need_for_internal_holdout(self):
        self.write_partition("test", [11, 14], labels=True)
        assigned = assign_splits(read_data(self.config).metadata, self.config)
        self.assertFalse(assigned.split.eq("internal_test").any())

    def test_cuda_discovery_and_regression_metrics(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(training_device("auto").type, "cpu")
            with self.assertRaises(RuntimeError):
                training_device("cuda")
        y = np.array([1.0, 3.0])
        scores = regression_metrics(y, np.array([2.0, 2.0]))
        self.assertEqual(scores, {"n": 2, "mae": 1.0, "mse": 1.0, "rmse": 1.0, "r2": 0.0})

    def test_network_output_shapes(self):
        for name, dims in [("mlp", (7,)), ("cnn1d", (4, 8)), ("lstm", (8, 4))]:
            model = create_network(name, dims, self.config)
            self.assertEqual(tuple(model(torch.zeros((2, *dims))).shape), (2, 1))

    def test_predictions_and_submission_with_unlabeled_test(self):
        raw = read_data(self.config)
        prepare(self.config, raw)
        prepared = PreparedData(self.config)
        self.config["inference_repeats"] = 2
        root = train_model("mlp", prepared, self.config, seed=42, quick=True)
        # Thread limiting is orthogonal to checking prediction artifacts and label masking.
        with patch.dict(sys.modules, {"threadpoolctl": SimpleNamespace(
                threadpool_limits=lambda _: nullcontext())}):
            metrics = evaluate(root, prepared, self.config, raw)
        self.assertFalse(any(score["split"] == "official_test" for score in metrics["scores"]))
        self.assertTrue(any(score["split"] == "internal_test" for score in metrics["scores"]))
        output = Path(self.config["output_dir"]) / "predictions"
        with ZipFile(output / "mlp_42_submission.zip") as archive:
            with archive.open("CMP-test-removalrate.csv") as stream:
                predictions = pd.read_csv(stream, dtype={"WAFER_ID": str})
        self.assertEqual(list(predictions.columns), ["WAFER_ID", "STAGE", "AVG_REMOVAL_RATE"])
        self.assertEqual(set(predictions.WAFER_ID), {"011", "014"})
        self.assertEqual(len(predictions), 4)

    def test_archive_preserves_only_recognized_csv_basenames(self):
        zip_path = self.temp / "import.zip"
        output = self.temp / "archive"
        output.mkdir()
        with ZipFile(zip_path, "w") as archive:
            archive.writestr("../CMP-training-001.csv", "field\nvalue\n")
            archive.writestr("../ignore.txt", "unexpected")
        self.assertEqual(extract(zip_path, output), 1)
        self.assertTrue((output / "CMP-training-001.csv").is_file())
        self.assertFalse((self.temp / "ignore.txt").exists())

    def test_chronological_holdout_purges_overlapping_wafer_intervals(self):
        metadata = pd.DataFrame(
            {"WAFER_ID": [str(i) for i in range(10)], "official_split": ["training"] * 10,
             "target": np.arange(10), "machine": ["1"] * 10, "machine_count": [1] * 10,
             "start_time": np.arange(10) * 10, "duration": [85, 5, 5, 5, 5, 5, 5, 5, 5, 5]})
        config = {**self.config, "chronological_holdout": True}
        split = assign_splits(metadata, config).split
        self.assertEqual(split.iloc[0], "excluded")
        self.assertEqual(list(split.iloc[-4:]), ["val", "val", "internal_test", "internal_test"])

    def test_extreme_target_filter_only_changes_training_rows(self):
        raw = read_data(self.config)
        standard = assign_splits(raw.metadata, self.config)
        excluded = standard.loc[standard.split.eq("train")].iloc[0]
        raw.metadata.loc[excluded.name, "target"] = 5000
        filtered = prepare({**self.config, "max_train_target": 4000}, raw)
        keys = ["WAFER_ID", "STAGE", "split"]
        expected = standard.loc[standard.split.isin(["val", "official_test", "internal_test"]), keys]
        actual = filtered.loc[filtered.split.isin(["val", "official_test", "internal_test"]), keys]
        self.assertEqual(list(actual.itertuples(index=False, name=None)),
                         list(expected.itertuples(index=False, name=None)))
        self.assertEqual(filtered.split.eq("train").sum(), standard.split.eq("train").sum() - 1)
