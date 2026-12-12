"""Export a fixed-shape trained network and verify a real held-out input batch."""
from pathlib import Path
import shutil
import tempfile

import numpy as np

import _bootstrap
from src.trainer import PreparedData, load_model
from src.utils import config_parser, load_config, write_json


def main():
    parser = config_parser(__doc__)
    parser.add_argument("--model", required=True, choices=("mlp", "cnn1d"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--variant", help="Experiment directory name, such as cnn_small")
    args = parser.parse_args()
    config = load_config(args.config)
    onnx_root = Path(config["output_dir"]) / "onnx"
    if args.variant:
        for name in ("processed_dir", "output_dir"):
            config[name] = (Path(config[name]) / "experiments" / args.variant).as_posix()
    seed = config["seed"] if args.seed is None else args.seed
    output = Path(config["output_dir"])
    root = output / "checkpoints" / args.model / str(seed)
    model, info, _ = load_model(root)
    prepared = PreparedData(config)
    if info["quick"] or info["data_fingerprint"] != prepared.fingerprint():
        raise ValueError("Export requires a matching formal checkpoint and prepared dataset")

    import onnx
    import onnxruntime as ort
    import torch

    class PublishedScale(torch.nn.Module):
        def __init__(self, network, mean, scale):
            super().__init__()
            self.network = network
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

        def forward(self, inputs):
            return self.network(inputs) * self.scale + self.mean

    features = prepared.features(args.model, info["view"])
    held_out = np.flatnonzero(prepared.metadata.split.isin(["official_test", "internal_test"]).to_numpy())
    if not len(held_out):
        raise ValueError("A held-out wafer-stage is needed to generate golden vectors")
    offsets = np.linspace(0, len(held_out) - 1, min(8, len(held_out)), dtype=int)
    indices = held_out[offsets]
    x = np.ascontiguousarray(features[indices])
    wrapped = PublishedScale(model, *info["target_scaler"]).eval()
    with torch.inference_mode():
        reference = wrapped(torch.from_numpy(x)).numpy()
    export_name = args.variant or args.model
    target = onnx_root / f"{export_name}_{seed}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staging = Path(directory)
        path = staging / "model.onnx"
        torch.onnx.export(wrapped, torch.from_numpy(x[:1]), path.as_posix(),
                          input_names=["features"], output_names=["mrr"], opset_version=17,
                          dynamo=False)
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        options = ort.SessionOptions()
        options.intra_op_num_threads = info["config"]["threads"]
        session = ort.InferenceSession(path.as_posix(), sess_options=options, providers=["CPUExecutionProvider"])
        predictions = np.concatenate([session.run(["mrr"], {"features": row[None]})[0] for row in x])
        np.testing.assert_allclose(predictions, reference, atol=1e-4, rtol=1e-5)
        np.savez(staging / "golden_vectors.npz", input=x, pytorch=reference, onnxruntime=predictions)
        np.savez(staging / "weights.npz",
                 **{name: value.detach().cpu().numpy() for name, value in wrapped.state_dict().items()})
        keys = config["sample_id_columns"]
        prepared.metadata.loc[indices, [*keys, "split"]].to_csv(staging / "golden_sample_ids.csv", index=False)
        shutil.copyfile(root / "preprocessing.json", staging / "preprocessing.json")
        write_json(staging / "interface.json",
                   {"model": args.model, "variant": args.variant, "seed": seed, "checkpoint_best_epoch": info["best_epoch"],
                    "data_fingerprint": info["data_fingerprint"], "input": "features", "output": "mrr",
                    "input_shape": [1, *info["shape"]], "output_shape": [1, 1], "dtype": "float32",
                    "layout": "BFT" if args.model == "cnn1d" else "BD",
                    "feature_order": prepared.state["feature_order"][info["view"]],
                    "target_scale": config["target_unit"], "opset": 17,
                    "ops": sorted({node.op_type for node in graph.graph.node}),
                    "atol": 1e-4, "rtol": 1e-5,
                    "max_absolute_error": float(np.abs(predictions - reference).max()),
                    "mean_absolute_error": float(np.abs(predictions - reference).mean()),
                    "n_vectors": len(indices)})
        target.mkdir(parents=True, exist_ok=True)
        for artifact in staging.iterdir():
            artifact.replace(target / artifact.name)
    print(target)


if __name__ == "__main__":
    main()
