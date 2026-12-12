MODELS = ("mean", "linear", "ridge", "random_forest", "xgboost", "mlp", "cnn1d", "lstm")
DEEP = ("mlp", "cnn1d", "lstm")


def create_network(name, shape, config):
    if name == "mlp":
        from .mlp import MLP

        return MLP(shape[-1], config["mlp_widths"], config["dropout"])
    if name == "cnn1d":
        from .cnn1d import CNN1D

        return CNN1D(shape[0], config["cnn_widths"])
    if name == "lstm":
        from .lstm import LSTM

        return LSTM(shape[-1], config["lstm_hidden"])
    raise ValueError(f"Unknown neural network: {name}")
