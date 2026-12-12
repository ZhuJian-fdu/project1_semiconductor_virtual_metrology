import _bootstrap
from src.preprocessing import prepare
from src.utils import config_parser, load_config

if __name__ == "__main__":
    parser = config_parser("Create group-safe statistical and time-series datasets")
    parser.add_argument("--sequence-length", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.sequence_length is not None:
        config["sequence_length"] = args.sequence_length
    print(prepare(config).groupby("split").target.agg(["size", "count"]).to_string())
