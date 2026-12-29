"""The version with no HMM under harsher costs and later trades. Run after the tests.

Usage: python scripts/crypto_checks.py path/to/crypto.parquet
"""

import sys

import pandas as pd
from crypto_develop import CASES, describe, load
from crypto_test import END, START

from regime_detection.crypto.simulate import simulate
from regime_detection.crypto.strategy import simple_weights
from regime_detection.experiment import ROOT

if __name__ == "__main__":
    market = load(sys.argv[1], END)
    target = simple_weights(market)
    rows = {
        name: describe(simulate(target, market, **case).loc[START:])
        for name, case in ({"headline": {}} | CASES).items()
    }
    table = pd.DataFrame(rows).T.round(3)
    table.to_csv(ROOT / "reports/crypto_simple_checks.csv", index_label="case")
    print(table.to_string())
