"""The C++ engine in `cpp/`, called from Python. It is built on first use with the C++ compiler."""

import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import UNIVERSE, Bars
from .live import binance_name

CPP = Path(__file__).parents[2] / "cpp"
FLAGS = ["-std=c++20", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC"]
TABLES = ("open", "high", "low", "close", "dollars", "variance", "signed")
HOUR, DAY = pd.Timedelta(hours=1), pd.Timedelta(days=1)
PERIOD = ["hour", "price", "funding", "cost", "traded", "gross", "net_exposure", "coins"]


def compiler() -> str | None:
    return os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")


def build() -> Path:
    """The library, named by the hash of its sources so that a change is always rebuilt."""
    sources = sorted((CPP / "src").glob("*.cpp"))
    files = sources + sorted((CPP / "include").rglob("*.h*"))
    key = hashlib.sha256(b"".join(f.read_bytes() for f in files) + " ".join(FLAGS).encode())
    out = CPP / "build" / f"engine_{key.hexdigest()[:12]}.so"
    if not out.exists():
        if compiler() is None:
            raise RuntimeError("the C++ engine needs g++ or clang++")
        out.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=out.parent) as folder:
            made = Path(folder) / out.name
            command = [compiler(), *FLAGS, f"-I{CPP / 'include'}", *map(str, sources), "-o", made]
            subprocess.run(command, check=True)
            made.replace(out)
    return out


def library() -> ct.CDLL:
    lib = ct.CDLL(str(build()))
    for name, result in {"error": ct.c_char_p, "column": ct.c_char_p, "new": ct.c_void_p,
                         "columns": ct.c_int64, "rows": ct.c_int64, "replay": ct.c_int64,
                         "free": None, "inputs": None, "state": None}.items():  # fmt: skip
        getattr(lib, f"crypto_{name}").restype = result
    return lib


def pointer(x: np.ndarray) -> ct.c_void_p:
    return x.ctypes.data_as(ct.c_void_p)


def doubles(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float64)


def files(paths) -> ct.Array:
    return (ct.c_char_p * len(paths))(*[os.fsencode(p) for p in paths])


class Engine:
    """Takes hourly bars in order and gives the model's inputs, forecasts and positions."""

    def __init__(self, coins, universe: int = UNIVERSE):
        self.lib, self.coins = library(), pd.Index(coins)
        bitcoin = self.coins.get_loc("BTC")
        sizes = map(ct.c_int64, (len(self.coins), bitcoin, universe))
        self.handle = ct.c_void_p(self.lib.crypto_new(*sizes))
        if not self.handle:
            raise RuntimeError(self.lib.crypto_error().decode())
        self.columns = [self.lib.crypto_column(ct.c_int64(i)).decode()
                        for i in range(self.lib.crypto_columns())]  # fmt: skip

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.crypto_free(self.handle)
            self.handle = None

    def call(self, name: str, *values) -> int:
        out = getattr(self.lib, f"crypto_{name}")(self.handle, *values)
        if out is not None and out < 0:
            raise RuntimeError(self.lib.crypto_error().decode())
        return out

    def load(self, paths) -> None:
        self.call("load", files(paths), ct.c_int64(len(paths)))

    def live_scale(self, facts: dict) -> None:
        """The same two corrections as `LiveModel.inputs`."""
        sizes = facts["size_by_rank"]
        size = doubles([sizes[str(i + 1)] for i in range(len(sizes))])
        first = pd.to_datetime([facts["listed"].get(binance_name(c)) for c in self.coins])
        listed = np.array([0 if pd.isna(t) else hour_number(t) for t in first], dtype=np.int64)
        self.call("live_scale", pointer(size), ct.c_int64(len(size)), pointer(listed))

    def push(self, bars: Bars) -> None:
        """Bars in order, with each day's funding given only once that day is over."""
        hours = bars.close.index
        fields = tables(bars, self.coins)
        funding = bars.funding.reindex(columns=self.coins)
        end = hours.normalize()
        starts = np.flatnonzero(np.r_[True, end[1:] != end[:-1]])
        for a, b in zip(starts, np.r_[starts[1:], len(hours)], strict=True):
            day = end[a] - DAY
            if day in funding.index:
                paid = doubles(funding.loc[day])
                self.call("funding", ct.c_int64(day_number(day)), pointer(paid))
            rows = [f[a:b] for f in fields]
            self.call("push", ct.c_int64(hour_number(hours[a])), ct.c_int64(b - a), group(rows))

    def inputs(self, with_model: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """The coin of each row, and the rows."""
        self.call("compute", ct.c_int(with_model))
        n = self.call("rows")
        coin, x = np.zeros(n, np.int64), np.zeros((n, len(self.columns)), np.float32)
        self.call("inputs", pointer(coin), pointer(x))
        return coin, x

    def state(self) -> dict[str, np.ndarray]:
        out = {k: np.zeros(len(self.coins)) for k in ("forecast", "volatility", "beta", "rank")}
        self.call("state", *map(pointer, out.values()))
        return out

    def decide(self, held: np.ndarray) -> np.ndarray:
        """Positions wanted, given what is held. Call after `inputs(with_model=True)`."""
        held, wanted = doubles(held), np.zeros(len(self.coins))
        self.call("decide", pointer(held), pointer(wanted))
        return wanted

    def replay(self, bars: Bars, models: dict, start, stop, at_execution: bool) -> pd.DataFrame:
        """Trade over history from an empty engine. `models` gives, by date, the files to use."""
        hours, fields = bars.close.index, tables(bars, self.coins)
        days = pd.date_range(bars.funding.index[0], bars.funding.index[-1])
        funding = doubles(bars.funding.reindex(index=days, columns=self.coins))
        dates = np.array([hour_number(pd.Timestamp(d)) for d in models], dtype=np.int64)
        paths = [f for group_ in models.values() for f in group_]
        out = np.zeros((len(hours) // 4 + 2, len(PERIOD)))
        numbers = [ct.c_int64(int(x)) for x in (
            hour_number(hours[0]), len(hours), day_number(days[0]), len(days), len(dates),
            len(paths) // len(dates), hour_number(pd.Timestamp(start)),
            hour_number(pd.Timestamp(stop)), len(out))]  # fmt: skip
        first, n, day, n_days, n_models, each, begin, end, room = numbers
        done = self.call("replay", first, n, group(fields), day, n_days, pointer(funding),
                         pointer(dates), files(paths), n_models, each, begin, end,
                         ct.c_int(at_execution), pointer(out), room)  # fmt: skip
        table = pd.DataFrame(out[:done], columns=PERIOD)
        table.index = pd.Timestamp(0) + pd.to_timedelta(table.pop("hour").to_numpy(), unit="h")
        return table.assign(net=table.price + table.funding - table.cost)


def shadow(bars: Bars, coins, paths, facts: dict, forecast, held, wanted) -> dict:
    """How far the engine's live decision is from the one that Python has just taken."""
    engine = Engine(bars.close.columns)
    engine.load(paths)
    engine.live_scale(facts)
    engine.push(bars)
    home, wide = engine.coins.get_indexer(coins), np.zeros(len(engine.coins))
    wide[home] = held
    start = time.perf_counter()
    engine.inputs(with_model=True)
    ours = engine.decide(wide)[home]
    took = time.perf_counter() - start
    theirs = engine.state()["forecast"][home]
    if not np.array_equal(np.isnan(theirs), np.isnan(forecast)):
        raise ValueError("the engine trades other coins")
    return {"forecast_gap": float(np.nanmax(np.abs(theirs - forecast))),
            "position_gap": float(np.abs(ours - wanted).max()),
            "microseconds": round(took * 1e6)}  # fmt: skip


def tables(bars: Bars, coins: pd.Index) -> list[np.ndarray]:
    return [doubles(getattr(bars, f).reindex(columns=coins)) for f in TABLES]


def group(arrays) -> ct.Array:
    return (ct.c_void_p * len(arrays))(*[a.ctypes.data for a in arrays])


def hour_number(t: pd.Timestamp) -> int:
    return int((t - pd.Timestamp(0)) // HOUR)


def day_number(t: pd.Timestamp) -> int:
    return int((t - pd.Timestamp(0)) // DAY)
