from pathlib import Path

import _bootstrap
from src.dataset import read_data
from src.evaluator import evaluate
from src.models import MODELS
from src.plots import evaluation_figures, importance
from src.preprocessing import prepare
from src.trainer import PreparedData, train_model
from src.utils import config_parser, environment, load_config, write_json


def benchmark(config, names, seeds, quick, raw, physics=False):
    prepared = PreparedData(config)
    results = []
    for name in names:
        run_seeds = seeds[:1] if name in ("mean", "linear", "ridge") else seeds
        for seed in run_seeds:
            print(f"Training {name}, seed {seed}", flush=True)
            root = train_model(name, prepared, config, seed, quick, physics)
            results.append(evaluate(root, prepared, config, raw))
            if name in ("random_forest", "xgboost") and seed == run_seeds[0] and not quick:
                importance(root, prepared, config)
    evaluation_figures(results, config)
    return results


def main():
    parser = config_parser("Train and compare models on a fixed group-safe split")
    parser.add_argument("--models", nargs="+", default=["all"], choices=["all", *MODELS])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--experiments", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    if args.quick:
        config["output_dir"] = (Path(config["output_dir"]) / "quick").as_posix()
    seeds = args.seeds or ([config["seed"]] if args.quick else config["seeds"])
    names = MODELS if "all" in args.models else args.models
    write_json(Path(config["output_dir"]) / "metrics" / "environment.json", environment())
    raw = read_data(config)
    prepare(config, raw)
    benchmark(config, names, seeds, args.quick, raw)
    if args.experiments:
        run_experiments(config, seeds, args.quick, raw)


def run_experiments(config, seeds, quick, raw):
    """Match reference and variant splits, seeds and settings within each experiment."""
    import pandas as pd

    base = Path(config["output_dir"])
    cases = [("physics_base", ("xgboost",), {}, None, False),
             ("physics_added", ("xgboost",), {}, None, True),
             ("mlp_default", ("mlp",), {}, None, False),
             ("mlp_small", ("mlp",), {"mlp_widths": [32, 16]}, None, False),
             ("cnn_small", ("cnn1d",), {"cnn_widths": [8, 16, 16]}, None, False),
             ("chronological", ("ridge", "xgboost"), {"chronological_holdout": True}, None, False),
             *[(f"sequence_{size}", ("cnn1d",), {"sequence_length": size}, None, False)
               for size in (64, 128, 256)]]
    stage_column = config.get("stage_column")
    if stage_column in raw.metadata:
        cases.append(("joint_stage", ("xgboost",), {}, None, False))
        cases.extend((f"stage_{i}", ("xgboost",), {}, stage, False)
                     for i, stage in enumerate(sorted(raw.metadata[stage_column].unique())))
    comparisons, status = [], []
    for label, models, changes, stage, physics in cases:
        local = {**config, **changes, "output_dir": (base / "experiments" / label).as_posix(),
                 "processed_dir": (Path(config["processed_dir"]) / "experiments" / label).as_posix()}
        try:
            prepare(local, raw, stage=stage)
            if physics:
                prepared = PreparedData(local)
                order = prepared.state["feature_order"]
                if order["physics"] == order["tabular"]:
                    raise ValueError("Configured proxy sensor channels unavailable after training screening")
        except ValueError as exc:
            if stage is None and not physics and not changes.get("chronological_holdout"):
                raise
            status.append({"experiment": label, "stage_filter": stage, "status": f"Not Run: {exc}"})
            continue
        results = benchmark(local, models, seeds, quick, raw, physics)
        status.append({"experiment": label, "stage_filter": stage, "status": "completed"})
        for result in results:
            comparisons.extend({"experiment": label, "stage_filter": stage,
                                **{k: v for k, v in result.items() if k != "scores"}, **score}
                               for score in result["scores"]
                               if score["split"] in ("official_test", "internal_test"))
    pd.DataFrame(comparisons).to_csv(base / "metrics" / "experiment_comparison.csv", index=False)
    write_json(base / "metrics" / "experiment_status.json", status)


if __name__ == "__main__":
    main()
