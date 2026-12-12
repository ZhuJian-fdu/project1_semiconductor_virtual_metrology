from pathlib import Path

import _bootstrap
from src.evaluator import evaluate
from src.models import MODELS
from src.plots import evaluation_figures
from src.trainer import PreparedData
from src.utils import config_parser, load_config

if __name__ == "__main__":
    parser = config_parser("Evaluate a previously trained checkpoint")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.quick:
        config["output_dir"] = (Path(config["output_dir"]) / "quick").as_posix()
    seed = config["seed"] if args.seed is None else args.seed
    root = Path(config["output_dir"]) / "checkpoints" / args.model / str(seed)
    result = evaluate(root, PreparedData(config), config, device=args.device)
    evaluation_figures([result], config, summary=False)
    print(result)
