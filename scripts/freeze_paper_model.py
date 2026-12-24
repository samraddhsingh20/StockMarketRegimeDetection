"""Fit the chosen version once on all US data in the repository and freeze it for paper trading."""

import json

from regime_detection.allocation import load_assets
from regime_detection.experiment import ROOT
from regime_detection.paper import save_model
from regime_detection.transfer import Version, fit_regime_model, market_features

version = Version(**json.loads((ROOT / "reports/transfer_choice.json").read_text())["version"])
if (version.signal, version.vol_scale) != ("positive", False):
    raise SystemExit("latest_signal only implements the 'positive' signal without scaling")
us = load_assets(ROOT / "data/us_1926_daily.csv")
model = fit_regime_model(
    market_features(us["market"], us["cash"]), version.trend_input, version.n_states
)
save_model(model, version, us.index[-1].date().isoformat(), ROOT / "paper/model.json")
print("forward mean by regime:", model.forward_mean.round(4))
