"""Live prices from Hyperliquid, an on-chain futures exchange. Public data, no account or key."""

import json
import time
import urllib.error
import urllib.request

import pandas as pd

from .strategy import Market

URL = "https://api.hyperliquid.xyz/info"
DAY_MS, PAGE = 86_400_000, 500  # the exchange returns at most 500 funding rows a request
PAUSE = 1.6  # seconds between requests, to stay inside 1,200 weight a minute
SHORTLIST = 60  # coins to download, twice the universe, picked by volume in the past 24 hours


class FeedError(RuntimeError):
    """The exchange could not be read, or its answer makes no sense."""


class Hyperliquid:
    def __init__(self, pause: float = PAUSE, attempts: int = 5):
        self.pause, self.attempts = pause, attempts

    def ask(self, **body):
        """One request, retried with growing waits."""
        data = json.dumps(body).encode()
        for attempt in range(self.attempts):
            time.sleep(self.pause * (1 if attempt == 0 else 2**attempt * 2))
            request = urllib.request.Request(URL, data, {"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=20) as answer:
                    return json.load(answer)
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
                last = error
        raise FeedError(f"{body.get('type')} failed {self.attempts} times: {last}")

    def coins(self) -> pd.DataFrame:
        """Every listed coin with its current price and volume."""
        meta, now = self.ask(type="metaAndAssetCtxs")
        rows = [
            {"coin": m["name"], "price": float(c["markPx"]), "volume": float(c["dayNtlVlm"])}
            for m, c in zip(meta["universe"], now, strict=True)
            if not m.get("isDelisted") and c.get("markPx")
        ]
        return pd.DataFrame(rows).set_index("coin")

    def candles(self, coin: str, start_ms: int, end_ms: int) -> pd.DataFrame:
        window = {"coin": coin, "interval": "1d", "startTime": start_ms, "endTime": end_ms}
        rows = self.ask(type="candleSnapshot", req=window)
        # `T` is the last millisecond of the day. A day that has not ended is left out.
        done = [r for r in rows if int(r["T"]) < end_ms]
        index = pd.to_datetime([int(r["t"]) for r in done], unit="ms").normalize()
        close = [float(r["c"]) for r in done]
        volume = [float(r["v"]) * float(r["c"]) for r in done]
        return pd.DataFrame({"close": close, "volume": volume}, index)

    def funding(self, coin: str, start_ms: int, end_ms: int) -> pd.Series:
        """Hourly funding rates paid by longs to shorts, by time of payment."""
        rows, start = [], start_ms
        while start <= end_ms:
            page = self.ask(type="fundingHistory", coin=coin, startTime=start, endTime=end_ms)
            rows += page
            if len(page) < PAGE:
                break
            start = int(page[-1]["time"]) + 1
        index = pd.to_datetime([int(r["time"]) for r in rows], unit="ms")
        return pd.Series([float(r["fundingRate"]) for r in rows], index, dtype=float)

    def book(self, coin: str) -> dict[str, list[tuple[float, float]]]:
        """Best 20 prices on each side, as (price, size). Bids are the lower side."""
        sides = self.ask(type="l2Book", coin=coin)["levels"]
        sides = [[(float(level["px"]), float(level["sz"])) for level in side] for side in sides]
        if not sides[0] or not sides[1]:
            raise FeedError(f"{coin} has an empty order book")
        bids, asks = sorted(sides, key=lambda side: side[0][0])
        if bids[0][0] >= asks[0][0]:
            raise FeedError(f"{coin} has a crossed order book")
        return {"bids": bids, "asks": asks}

    def history(self, now: pd.Timestamp, keep: set[str], days: int = 200) -> Market:
        """Daily data to the last midnight UTC, for the busiest coins and those already held."""
        listed = self.coins()
        chosen = set(listed["volume"].nlargest(SHORTLIST).index) | (keep & set(listed.index))
        end = now.normalize()
        end_ms = int(end.timestamp() * 1000)
        close, volume, funding = {}, {}, {}
        for coin in sorted(chosen):
            candles = self.candles(coin, end_ms - days * DAY_MS, end_ms)
            if candles.empty:
                continue
            paid = self.funding(coin, end_ms - 8 * DAY_MS, end_ms)
            close[coin], volume[coin] = candles["close"], candles["volume"]
            # A payment stamped 00:00 belongs to the day that has just ended.
            funding[coin] = paid.groupby((paid.index - pd.Timedelta(minutes=1)).normalize()).sum()
        index = pd.date_range(end - pd.Timedelta(days=days), end - pd.Timedelta(days=1))
        frames = [pd.DataFrame(x).reindex(index) for x in (close, volume, funding)]
        return Market(frames[0].ffill(limit=5), *frames[1:])
