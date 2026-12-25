"""After round 6: interval for the ratio, and the result corrected for every version tried."""

import numpy as np
import pandas as pd
from scipy.stats import norm

from regime_detection.backtest import sharpe
from regime_detection.experiment import ROOT, load_config
from regime_detection.stats import stationary_bootstrap_indices

SINGLE_TESTS, VERSIONS = 6, 740


def main() -> None:
    d = pd.read_csv(ROOT / "reports/momentum_daily_emerging.csv", index_col=0, parse_dates=True)
    pair = d[["HMM", "Unmanaged momentum"]].to_numpy()
    inf = load_config()["inference"]
    rng = np.random.default_rng(inf["seed"])
    draws = []
    for _ in range(inf["bootstrap_reps"]):
        x = pair[stationary_bootstrap_indices(len(pair), inf["mean_block"], rng)]
        draws.append(x.mean(axis=0) / x.std(axis=0, ddof=1) * np.sqrt(252))
    s = np.array(draws)
    gap, ratio = s[:, 0] - s[:, 1], s[:, 0] / np.where(s[:, 1] > 0, s[:, 1], np.nan)
    ratio = np.where(np.isnan(ratio), np.inf, ratio)
    ours, hold = sharpe(d["HMM"]), sharpe(d["Unmanaged momentum"])
    z = (ours - hold) / gap.std(ddof=1)
    p = 2 * norm.sf(z)
    out = {
        "ratio": ours / hold,
        "ratio_low": np.percentile(ratio, 2.5),
        "ratio_high": np.percentile(ratio, 97.5),
        "share_of_draws_at_least_1_5": (ratio >= 1.5).mean(),
        "gap": ours - hold,
        "gap_low": np.percentile(gap, 2.5),
        "gap_high": np.percentile(gap, 97.5),
        "gap_standard_error": gap.std(ddof=1),
        "z": z,
        "p": p,
        "p_corrected_for_single_tests": min(1, p * SINGLE_TESTS),
        "p_corrected_for_all_versions": min(1, p * VERSIONS),
    }
    table = pd.Series(out, name="value")
    table.to_csv(ROOT / "reports/momentum_robustness.csv", index_label="measure")
    print(table.to_string())


if __name__ == "__main__":
    main()
