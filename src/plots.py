"""Generate plots and retain the values used to draw them."""
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluator import regression_metrics
from .utils import write_json


class Figures:
    def __init__(self, config):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        self.plt = plt
        self.root = Path(config["output_dir"]) / "figures"
        self.root.mkdir(parents=True, exist_ok=True)

    def draw(self, name, data, function, xlabel, ylabel, title=None):
        fig, axes = self.plt.subplots(figsize=(8, 4.8), layout="constrained")
        function(axes)
        axes.set(xlabel=xlabel, ylabel=ylabel, title=title)
        fig.savefig(self.root / f"{name}.png", dpi=300)
        data.to_csv(self.root / f"{name}.csv", index=True)
        self.plt.close(fig)


def describe(raw, config):
    """Audit raw partitions and plot aggregate statistics from the delivered files."""
    output = Path(config["output_dir"]) / "metrics" / "eda"
    output.mkdir(parents=True, exist_ok=True)
    metadata = raw.metadata
    raw.files.to_csv(output / "file_manifest.csv", index=False)
    raw.missing.to_csv(output / "missing.csv", index=False)
    metadata.to_csv(output / "wafer_stage_samples.csv", index=False)
    summaries = metadata.groupby("official_split").agg(
        records=("raw_length", "sum"), wafers=(config["group_column"], "nunique"),
        samples=("length", "size"), labeled=("target", "count"), duplicates=("duplicates", "sum"),
        invalid_timestamps=("invalid_time", "sum"), repeated_timestamps=("tied_times", "sum"),
        multiple_machine_samples=("machine_count", lambda values: int((values > 1).sum())),
    )
    stage, machine = config.get("stage_column"), config.get("machine_column")
    categorical = set(config["categorical_columns"])
    excluded = {*config["sample_id_columns"], config["time_column"], *config["exclude_columns"], *categorical}
    first = raw.samples[0]
    channels = [column for column in first.select_dtypes(include="number") if column not in excluded]
    summaries["continuous_channels"] = len(channels)
    summaries["categorical_channels"] = len(set(first.columns) & categorical)
    if machine in first:
        for split in summaries.index:
            groups = metadata.official_split.eq(split)
            summaries.loc[split, "machines"] = len(set().union(
                *(set(raw.samples[i][machine].dropna()) for i in metadata.index[groups])))
    summaries.to_csv(output / "partition_summary.csv")
    write_json(output / "official_overlap.json", raw.overlap)
    write_json(output / "official_overlap_counts.json", {pair: len(ids) for pair, ids in raw.overlap.items()})
    if stage in metadata:
        metadata.groupby(["official_split", stage]).target.agg(["size", "count", "mean", "std", "min", "max"]).to_csv(
            output / "stage_distribution.csv")
    metadata.groupby(["official_split", "machine"]).target.agg(["size", "count", "mean", "std", "min", "max"]).to_csv(
        output / "machine_distribution.csv")
    stats = []
    sample_means = pd.DataFrame(index=metadata.index)
    for channel in channels:
        sample_values = [pd.to_numeric(frame[channel], errors="coerce").replace([np.inf, -np.inf], np.nan)
                         for frame in raw.samples]
        sample_means[channel] = [values.mean() for values in sample_values]
        for split in summaries.index:
            values = pd.concat([sample_values[i] for i in metadata.index[metadata.official_split.eq(split)]])
            stats.append({"split": split, "channel": channel, **values.describe().to_dict()})
    pd.DataFrame(stats).to_csv(output / "sensor_ranges.csv", index=False)
    labeled_training = metadata.official_split.eq("training") & metadata.target.notna()
    sample_means.loc[labeled_training].corrwith(metadata.loc[labeled_training, "target"]).rename(
        "pearson_r_with_mrr").to_csv(output / "training_sensor_mean_to_mrr.csv")
    figures = Figures(config)
    label = f"MRR ({config['target_unit']})"
    labeled = metadata.loc[metadata.target.notna()]
    def mrr_histogram(ax):
        minimum, maximum = labeled.target.min(), labeled.target.max()
        if minimum > 0 and maximum > 10 * minimum:
            ax.hist(labeled.target, bins=np.geomspace(minimum, maximum, 65))
            ax.set_xscale("log")
        else:
            ax.hist(labeled.target, bins=30)

    figures.draw("01_mrr_distribution", labeled, mrr_histogram, label, "Wafer-stages")
    missing = raw.missing.pivot(index="column", columns="split", values="missing")
    figures.draw("02_missing_values", missing, lambda ax: missing.plot.barh(ax=ax), "Missing records", "Field")
    if channels:
        first_time = first[config["time_column"]]
        series = first[channels[:4]].copy().set_index(first_time - first_time.iloc[0])
        series.index.name = "elapsed_published_timestamp"
        figures.draw("03_sensor_time_series", series, lambda ax: series.plot(ax=ax),
                     "Elapsed time (published timestamp scale)", "Published sensor value")
    figures.draw("04_sequence_length_distribution", metadata,
                 lambda ax: ax.hist(metadata.length, bins=30), "Cleaned records per wafer-stage", "Wafer-stages")
    if channels:
        matrix = sample_means.corr()

        def heatmap(ax):
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="coolwarm")
            names = range(len(matrix))
            ax.set_xticks(names, names)
            ax.set_yticks(names, names)
            ax.figure.colorbar(image, ax=ax, label="Pearson r")

        matrix.to_csv(output / "sensor_correlation.csv")
        pd.Series(channels, name="sensor").to_csv(output / "correlation_sensor_index.csv", index_label="index")
        figures.draw("05_feature_correlation", matrix, heatmap, "Sensor index", "Sensor index",
                     "Correlation of wafer-stage sensor means")
    for name, key in [("06_mrr_by_stage", stage), ("07_mrr_by_machine", "machine")]:
        if key in labeled and not labeled.empty:
            groups = list(labeled.groupby(key))
            figures.draw(name, labeled, lambda ax: (
                ax.boxplot([table.target for _, table in groups]),
                ax.set_xticks(range(1, len(groups) + 1), [value for value, _ in groups])),
                key, label)


def evaluation_figures(results, config, summary=True):
    output = Path(config["output_dir"])
    figures = Figures(config)
    observations = []
    for result in results:
        name, seed = result["model"], result["seed"]
        selected = "internal_test" if any(score["split"] == "internal_test" for score in result["scores"]) else "official_test"
        scores = next((score for score in result["scores"]
                       if score["split"] == selected and score["stage"] == "all"), None)
        if scores:
            observations.append({**{key: value for key, value in result.items() if key != "scores"}, **scores})
        tag = f"{name}_{seed}"
        history_path = output / "checkpoints" / name / str(seed) / "history.csv"
        if history_path.exists():
            history = pd.read_csv(history_path).set_index("epoch")
            for number, column in [("08", "train_mse"), ("09", "val_mse")]:
                figures.draw(f"{number}_{column}_{tag}", history, lambda ax: history[column].plot(ax=ax),
                             "Epoch", "MSE (published scale squared)")
        if scores:
            predictions = pd.read_csv(output / "predictions" / f"{tag}.csv")
            predictions = predictions.loc[predictions.split.eq(selected) & predictions.target.notna()]
            r2 = f"{scores['r2']:.3g}" if scores["r2"] is not None else "undefined"
            heading = f"{tag} | MAE {scores['mae']:.3g}, RMSE {scores['rmse']:.3g}, R² {r2}"

            def agreement(ax):
                ax.scatter(predictions.target, predictions.prediction, s=9, alpha=0.6)
                bounds = predictions[["target", "prediction"]].to_numpy()
                ax.axline((bounds.min(), bounds.min()), slope=1, linestyle="--", color="gray")

            figures.draw(f"10_actual_vs_predicted_{tag}", predictions, agreement,
                         "Measured MRR (published scale)", "Predicted MRR (published scale)", heading)
            figures.draw(f"11_prediction_residuals_{tag}", predictions,
                         lambda ax: ax.hist(predictions.residual, bins=25),
                         "Measured minus predicted MRR (published scale)", "Wafer-stages", heading)
    if not observations or not summary:
        return
    scores = pd.DataFrame(observations)
    scores.to_csv(output / "metrics" / "benchmark_runs.csv", index=False)
    metrics = ["mae", "mse", "rmse", "r2", "training_seconds", "latency_ms", "end_to_end_ms",
               "throughput_per_s", "model_bytes", "parameters", "macs"]
    for field in metrics:
        scores[field] = pd.to_numeric(scores.get(field, np.nan))
    means = scores.groupby(["split", "model"])[metrics].agg(["mean", "std", "count"])
    means.to_csv(output / "metrics" / "benchmark_summary.csv")
    for split, table in means.groupby(level="split"):
        table = table.droplevel("split")
        for tag, field in [("12", "mae"), ("13", "rmse"), ("14", "r2"), ("17", "model_bytes")]:
            figures.draw(f"{tag}_{field}_comparison_{split}", table[field],
                         lambda ax: table[field]["mean"].plot.bar(ax=ax, yerr=table[field]["std"].fillna(0)),
                         "Model", field.upper())

        def tradeoff(ax):
            for name, row in table.iterrows():
                ax.scatter(row[("latency_ms", "mean")], row[("mae", "mean")], label=name)
            ax.set_xscale("log")
            ax.legend()

        figures.draw(f"15_accuracy_latency_tradeoff_{split}", table[["mae", "latency_ms"]],
                     tradeoff, "Median single-sample CPU latency (ms)", "MAE (published scale)")


def importance(root, prepared, config):
    """Group validation permutations by raw sensor to preserve within-sensor statistics."""
    from .trainer import load_model

    model, info, _ = load_model(root)
    features = prepared.features(info["name"], info["view"])
    validation = prepared.mask("val")
    x, y = features[validation], prepared.y[validation]
    baseline = regression_metrics(y, model.predict(x))["mae"]
    rng = np.random.default_rng(info["seed"])
    scores = []
    names = prepared.state["feature_order"][info["view"]]
    for channel in sorted({name.split("__")[0] for name in names}):
        columns = [i for i, name in enumerate(names) if name.split("__")[0] == channel]
        differences = []
        for _ in range(5):
            copied = x.copy()
            copied[:, columns] = x[rng.permutation(len(x))][:, columns]
            differences.append(regression_metrics(y, model.predict(copied))["mae"] - baseline)
        scores.append({"sensor": channel, "mae_increase": np.mean(differences), "std": np.std(differences)})
    table = pd.DataFrame(scores).set_index("sensor").sort_values("mae_increase", ascending=False)
    output = Path(config["output_dir"]) / "metrics"
    table.to_csv(output / f"importance_{info['name']}_{info['seed']}.csv")
    top = table.head(15).iloc[::-1]
    Figures(config).draw(f"16_feature_importance_{info['name']}_{info['seed']}", top,
                         lambda ax: top.mae_increase.plot.barh(ax=ax, xerr=top["std"]),
                         "Validation MAE increase under permutation", "Sensor")
