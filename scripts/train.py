from pathlib import Path

import _bootstrap
from src.models import MODELS
from src.trainer import PreparedData, train_model
from src.utils import config_parser, environment, load_config, write_json

if __name__ == "__main__":
    parser = config_parser("Train a single virtual metrology regressor")
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    if args.quick:
        config["output_dir"] = (Path(config["output_dir"]) / "quick").as_posix()
    write_json(Path(config["output_dir"]) / "metrics" / "environment.json", environment())
    print(train_model(args.model, PreparedData(config), config,
                      config["seed"] if args.seed is None else args.seed, args.quick))
