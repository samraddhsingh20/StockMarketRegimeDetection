"""Reproduce the first version of this project and isolate its look-ahead bias.

The original code fitted one HMM on 2000-2017, then called hmmlearn's `predict` on the whole
2018-2023 window. `predict` runs Viterbi, which picks the best path given ALL observations, so the
label for a day in 2019 depended on data up to 2023. Shifting the labels by a day does not fix that.

Everything below follows the original: log returns, 14-day volatility, 5 bps, Sharpe with no cash
rate, first trade not charged. Only the way states are inferred changes from row to row.
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from regime_detection.data import build_features, load_prices
from regime_detection.experiment import ROOT
from regime_detection.hmm import HMMParams, forward_filter


def original_sharpe(state: np.ndarray, log_return: pd.Series) -> tuple[float, float, pd.Series]:
    position = pd.Series(1.0 - state, index=log_return.index).shift(1)
    net = (position * log_return - position.diff().abs().fillna(0) * 5e-4).dropna()
    hold = log_return.loc[net.index]
    return tuple(x.mean() / x.std() * np.sqrt(252) for x in (net, hold)) + (net,)


def main() -> None:
    prices = load_prices(ROOT / "data/spy_tbill_daily.csv")["2000":"2023"]
    feats = build_features(prices, 14)
    train, test = feats[:"2017"], feats["2018":]
    mu, sd = train.mean(), train.std(ddof=0)
    z_train, z_test = ((f - mu) / sd for f in (train, test))
    model = GaussianHMM(2, "full", n_iter=1000, random_state=42).fit(z_train.to_numpy())
    order = np.argsort(model.covars_[:, 1, 1])
    params = HMMParams(model.startprob_, model.transmat_, model.means_, model.covars_)
    params = params.reorder(order)
    rank = np.argsort(order)

    x = z_test.to_numpy()
    viterbi = rank[model.predict(x)]
    smoothed = rank[model.predict_proba(x).argmax(axis=1)]
    filtered = forward_filter(x, params)[0].argmax(axis=1)

    rows, nets = {}, {}
    for name, state in {
        "Viterbi on the whole window (original)": viterbi,
        "Smoothed probabilities (also uses the future)": smoothed,
        "Filtered probabilities (causal)": filtered,
    }.items():
        strat, hold, nets[name] = original_sharpe(state, test["log_return"])
        rows[name] = {
            "strategy": strat,
            "buy_and_hold": hold,
            "ratio": strat / hold,
            "days_unlike_original": int((state != viterbi).sum()),
        }
    table = pd.DataFrame(rows).T
    table.round(3).to_csv(ROOT / "reports/original_audit.csv", index_label="state_inference")
    print(table.round(3).to_string())
    differ = pd.Series(viterbi != filtered, index=test.index).shift(1, fill_value=False)
    gap = nets["Viterbi on the whole window (original)"] - nets["Filtered probabilities (causal)"]
    print(f"\nlog return the original gains over the causal version: {gap.sum():.3f}")
    print(f"of which on the {int(differ.sum())} days they disagree: {gap[differ].sum():.3f}")


if __name__ == "__main__":
    main()
