import _bootstrap
from src.dataset import read_data
from src.plots import describe
from src.utils import config_parser, load_config

if __name__ == "__main__":
    args = config_parser("Audit PHM files and generate EDA figures").parse_args()
    config = load_config(args.config)
    raw = read_data(config)
    describe(raw, config)
    print(raw.metadata.groupby("official_split").target.agg(["size", "count"]).to_string())
