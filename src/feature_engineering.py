"""Statistical summaries on original, imputed time samples."""
import numpy as np

STATISTICS = ("mean", "std", "min", "max", "median", "q25", "q75", "rms",
              "range", "start", "end", "trend", "mean_abs_diff")


def summarize(values, time):
    """Return [sensor, statistic], with trend per published timestamp unit."""
    centered = time - time.mean()
    sum_squares = centered @ centered
    trend = centered @ values / sum_squares if sum_squares else np.zeros(values.shape[1])
    q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
    mean_diff = (np.abs(np.diff(values, axis=0)).mean(axis=0)
                 if len(values) > 1 else np.zeros(values.shape[1]))
    return np.column_stack([values.mean(0), values.std(0), values.min(0), values.max(0),
                            median, q25, q75, np.sqrt(np.mean(values ** 2, axis=0)),
                            np.ptp(values, axis=0), values[0], values[-1], trend, mean_diff])


def rotation_proxies(values, columns, spec):
    """Return descriptive scaled-channel proxies, without inferring physical units."""
    if not spec or any(column not in columns for column in spec.values()):
        return np.empty(0)
    pressure, wafer, pad = (values[:, columns.index(spec[name])]
                            for name in ("pressure", "wafer_rotation", "pad_rotation"))
    return np.array([np.mean((wafer != 0) & (pad != 0)), np.mean(pressure * np.abs(wafer)),
                     np.mean(pressure * np.abs(pad))])


PROXY_NAMES = ["proxy__reported_rotation_coactivity", "proxy__pressure_x_wafer_rotation",
               "proxy__pressure_x_pad_rotation"]
