"""Fill simulated orders against the exchange's real order book."""

from dataclasses import dataclass

TAKER_FEE = 0.00045  # Hyperliquid's base rate for orders that trade at once
MAX_SLIPPAGE = 0.005  # never pay more than 0.5% away from the middle price
MIN_ORDER = 10.0  # dollars, the exchange's smallest order


@dataclass(frozen=True)
class Fill:
    coin: str
    units: float  # positive when bought
    price: float
    middle: float
    fee: float

    @property
    def slippage_bps(self) -> float:
        side = 1 if self.units > 0 else -1
        return side * (self.price / self.middle - 1) * 1e4


def fill(coin: str, dollars: float, book: dict[str, list[tuple[float, float]]]) -> Fill | None:
    """Walk the book level by level. What does not fit inside the slippage limit is not traded."""
    if abs(dollars) < MIN_ORDER:
        return None
    middle = (book["bids"][0][0] + book["asks"][0][0]) / 2
    side = 1 if dollars > 0 else -1
    left, units, paid = abs(dollars) / middle, 0.0, 0.0
    for price, size in book["asks" if side > 0 else "bids"]:
        if side * (price / middle - 1) > MAX_SLIPPAGE or left <= 0:
            break
        take = min(size, left)
        units, paid, left = units + take, paid + take * price, left - take
    if units == 0:
        return None
    return Fill(coin, side * units, paid / units, middle, paid * TAKER_FEE)
