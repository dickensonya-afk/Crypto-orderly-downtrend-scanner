import argparse
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
GATE_CANDLES_URL = "https://api.gateio.ws/api/v4/spot/candlesticks"


@dataclass
class Candle:
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class PatternScore:
    symbol: str
    exchange: str
    log_slope_per_bar: float
    log_r2: float
    efficiency_ratio: float
    sma10_smoothness: float
    below_sma10_ratio: float
    tight_range_ratio: float
    composite_score: float
    is_match: bool


def _to_float(val: object) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return num


def sanitize_candles(raw_candles: List[Candle]) -> List[Candle]:
    """Sort by timestamp, deduplicate, and drop invalid/non-positive candles."""
    valid: Dict[int, Candle] = {}
    for c in raw_candles:
        if (
            c.ts > 0
            and math.isfinite(c.open)
            and math.isfinite(c.high)
            and math.isfinite(c.low)
            and math.isfinite(c.close)
            and math.isfinite(c.volume)
            and c.open > 0.0
            and c.high > 0.0
            and c.low > 0.0
            and c.close > 0.0
            and c.volume >= 0.0
            and c.high >= max(c.open, c.close, c.low)
            and c.low <= min(c.open, c.close, c.high)
        ):
            valid[c.ts] = c
    return [valid[ts] for ts in sorted(valid.keys())]


def compute_sma(values: List[float], period: int) -> List[Optional[float]]:
    """Compute Simple Moving Average; returns None until `period` values exist."""
    if period <= 0 or len(values) < period:
        return [None] * len(values)
    out: List[Optional[float]] = [None] * len(values)
    window_sum = sum(values[:period])
    out[period - 1] = window_sum / period
    for i in range(period, len(values)):
        window_sum += values[i] - values[i - period]
        out[i] = window_sum / period
    return out


def _ols_slope_and_r2(ys: List[float]) -> Tuple[float, float]:
    """Ordinary least squares slope and R^2 against index x = 0..n-1."""
    n = len(ys)
    if n < 3:
        return 0.0, 0.0
    mean_x = (n - 1) / 2.0
    mean_y = sum(ys) / n

    s_xx = sum((i - mean_x) ** 2 for i in range(n))
    if s_xx <= 1e-12:
        return 0.0, 0.0

    s_xy = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(ys))
    s_yy = sum((y - mean_y) ** 2 for y in ys)
    if s_yy <= 1e-15:
        return 0.0, 0.0

    slope = s_xy / s_xx
    denom = math.sqrt(s_xx * s_yy)
    if denom <= 1e-15:
        return slope, 0.0
    r = s_xy / denom
    r2 = max(0.0, min(1.0, r * r))
    return slope, r2


def score_orderly_downtrend(
    candles: List[Candle],
    symbol: str,
    exchange: str,
    window: int = 25,
    baseline_window: int = 60,
    min_r2: float = 0.65,
    min_below_sma10: float = 0.65,
    max_tight_range_ratio: float = 1.15,
) -> Optional[PatternScore]:
    """
    Quantify:
      1) Orderly negative log-price drift (negative slope + high R^2 + high efficiency ratio)
      2) Smoothness of 10-SMA (low second-difference jitter relative to 10-SMA movement)
      3) Tight range (recent average log high-low range vs longer baseline range)
    """
    clean = sanitize_candles(candles)
    needed = max(window + 10, baseline_window, 20)
    if len(clean) < needed or window < 5:
        return None

    closes = [c.close for c in clean]
    log_closes = [math.log(p) for p in closes]
    sma10 = compute_sma(closes, 10)

    recent_log = log_closes[-window:]
    slope, r2 = _ols_slope_and_r2(recent_log)

    net_move = abs(recent_log[-1] - recent_log[0])
    path_len = sum(abs(recent_log[i] - recent_log[i - 1]) for i in range(1, window))
    eff_ratio = (net_move / path_len) if path_len > 1e-12 else 0.0

    recent_sma10 = sma10[-window:]
    if any(v is None or v <= 0.0 for v in recent_sma10):
        return None
    log_sma10 = [math.log(v) for v in recent_sma10 if v is not None]

    first_diffs = [log_sma10[i] - log_sma10[i - 1] for i in range(1, len(log_sma10))]
    second_diffs = [first_diffs[i] - first_diffs[i - 1] for i in range(1, len(first_diffs))]
    mean_abs_d1 = sum(abs(d) for d in first_diffs) / max(1, len(first_diffs))
    rms_d2 = math.sqrt(sum(d * d for d in second_diffs) / max(1, len(second_diffs)))
    sma10_smoothness = 1.0 / (1.0 + (rms_d2 / max(mean_abs_d1, 1e-6)))

    recent_closes = closes[-window:]
    below_count = sum(
        1 for c_px, m_px in zip(recent_closes, recent_sma10) if m_px is not None and c_px <= m_px
    )
    below_sma10_ratio = below_count / window

    log_ranges = [math.log(c.high / c.low) for c in clean]
    recent_range = sum(log_ranges[-window:]) / window
    base_slice = log_ranges[-baseline_window:]
    base_range = sum(base_slice) / len(base_slice)
    tight_range_ratio = (recent_range / base_range) if base_range > 1e-12 else 1.0

    is_downtrend = slope < -0.001
    is_match = (
        is_downtrend
        and r2 >= min_r2
        and below_sma10_ratio >= min_below_sma10
        and tight_range_ratio <= max_tight_range_ratio
    )

    slope_mag = max(0.0, -slope * 100.0)
    range_bonus = max(0.0, 1.5 - tight_range_ratio)
    composite = (
        0.35 * min(slope_mag, 5.0)
        + 0.30 * (r2 * 5.0)
        + 0.20 * (sma10_smoothness * 5.0)
        + 0.15 * (eff_ratio * 5.0)
        + 0.25 * range_bonus
    )

    return PatternScore(
        symbol=symbol,
        exchange=exchange,
        log_slope_per_bar=round(slope, 6),
        log_r2=round(r2, 4),
        efficiency_ratio=round(eff_ratio, 4),
        sma10_smoothness=round(sma10_smoothness, 4),
        below_sma10_ratio=round(below_sma10_ratio, 4),
        tight_range_ratio=round(tight_range_ratio, 4),
        composite_score=round(composite, 4),
        is_match=is_match,
    )


def _http_get_json(url: str, params: Dict[str, object], max_retries: int = 4) -> object:
    query = urlencode(params)
    full_url = f"{url}?{query}"
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; OrderlyTrendScanner/1.0)",
        "Accept": "application/json",
    }

    for attempt in range(max_retries + 1):
        req = Request(full_url, headers=headers)
        try:
            with urlopen(req, timeout=15) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except HTTPError as exc:
            retry_after_hdr = exc.headers.get("Retry-After") if exc.headers else None
            retry_after = _to_float(retry_after_hdr)
            if exc.code in (418, 429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_s = (
                    max(retry_after, 2.0)
                    if retry_after is not None
                    else (2.0 ** attempt) + random.uniform(0.2, 0.9)
                )
                time.sleep(min(sleep_s, 30.0))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {full_url}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            if attempt < max_retries:
                time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.5))
                continue
            raise RuntimeError(f"Network/JSON error for {full_url}: {exc}") from exc

    raise RuntimeError(f"Exhausted retries for {full_url}")


def fetch_binance_candles(symbol: str, interval: str = "1d", limit: int = 90) -> List[Candle]:
    """Binance spot klines: [open_time, open, high, low, close, volume, ...]."""
    norm_symbol = symbol.replace("/", "").replace("_", "").upper()
    data = _http_get_json(
        BINANCE_KLINES_URL,
        {"symbol": norm_symbol, "interval": interval, "limit": min(max(limit, 10), 1000)},
    )
    if not isinstance(data, list):
        return []

    candles: List[Candle] = []
    for row in data:
        if not isinstance(row, list) or len(row) < 6:
            continue
        ts_raw = _to_float(row[0])
        o = _to_float(row[1])
        h = _to_float(row[2])
        l = _to_float(row[3])
        c = _to_float(row[4])
        v = _to_float(row[5])
        if None in (ts_raw, o, h, l, c, v):
            continue
        candles.append(Candle(ts=int(ts_raw), open=o, high=h, low=l, close=c, volume=v))
    return sanitize_candles(candles)


def fetch_gate_candles(currency_pair: str, interval: str = "1d", limit: int = 90) -> List[Candle]:
    """
    Gate.io spot candlesticks: supports dict {'t','v','c','h','l','o'} and array
    [t, volume, close, high, low, open] formats.
    """
    pair = currency_pair.upper().replace("/", "_")
    if "_" not in pair and pair.endswith("USDT"):
        pair = f"{pair[:-4]}_USDT"

    data = _http_get_json(
        GATE_CANDLES_URL,
        {"currency_pair": pair, "interval": interval, "limit": min(max(limit, 1), 1000)},
    )
    if not isinstance(data, list):
        return []

    candles: List[Candle] = []
    for item in data:
        if isinstance(item, dict):
            ts_raw = _to_float(item.get("t"))
            o = _to_float(item.get("o"))
            h = _to_float(item.get("h"))
            l = _to_float(item.get("l"))
            c = _to_float(item.get("c"))
            v = _to_float(item.get("v"))
        elif isinstance(item, list) and len(item) >= 6:
            ts_raw = _to_float(item[0])
            v = _to_float(item[1])
            c = _to_float(item[2])
            h = _to_float(item[3])
            l = _to_float(item[4])
            o = _to_float(item[5])
        else:
            continue

        if None in (ts_raw, o, h, l, c, v):
            continue
        ts_ms = int(ts_raw * 1000) if ts_raw < 1e12 else int(ts_raw)
        candles.append(Candle(ts=ts_ms, open=o, high=h, low=l, close=c, volume=v))

    return sanitize_candles(candles)


def generate_fake_candles(
    n: int = 80,
    regime: str = "orderly_downtrend",
    seed: int = 42,
) -> List[Candle]:
    """Generate synthetic OHLCV candles for deterministic testing."""
    rng = random.Random(seed)
    start_ts = 1_760_000_000_000
    day_ms = 86_400_000
    price = 0.15
    candles: List[Candle] = []

    for i in range(n):
        ts = start_ts + i * day_ms
        if regime == "orderly_downtrend":
            if i < n - 30:
                ret = rng.gauss(-0.005, 0.025)
                half_span = rng.uniform(0.015, 0.035)
            else:
                ret = -0.016 + rng.gauss(0.0, 0.004)
                half_span = rng.uniform(0.006, 0.014)
        elif regime == "choppy_whipsaw":
            ret = rng.gauss(0.0, 0.045)
            half_span = rng.uniform(0.03, 0.07)
        else:
            ret = 0.014 + rng.gauss(0.0, 0.012)
            half_span = rng.uniform(0.01, 0.025)

        open_px = max(1e-6, price)
        close_px = max(1e-6, open_px * math.exp(ret))
        high_px = max(open_px, close_px) * (1.0 + half_span * 0.6)
        low_px = max(1e-7, min(open_px, close_px) * (1.0 - half_span * 0.6))
        vol = rng.uniform(50_000, 250_000)
        candles.append(
            Candle(ts=ts, open=open_px, high=high_px, low=low_px, close=close_px, volume=vol)
        )
        price = close_px

    return candles


def run_scan(
    symbols: List[str],
    mock: bool = False,
    interval: str = "1d",
    delay_sec: float = 0.35,
) -> List[PatternScore]:
    results: List[PatternScore] = []

    if mock:
        fixtures = [
            ("FAKE_WALKDOWN_USDT", "mock_binance", "orderly_downtrend", 101),
            ("FAKE_CHOP_USDT", "mock_binance", "choppy_whipsaw", 202),
            ("FAKE_UPTREND_USDT", "mock_gate", "uptrend", 303),
        ]
        for sym, exch, reg, sd in fixtures:
            sc = score_orderly_downtrend(generate_fake_candles(80, reg, sd), sym, exch)
            if sc is not None:
                results.append(sc)
        return sorted(results, key=lambda x: x.composite_score, reverse=True)

    for sym in symbols:
        for exchange, fetcher in (("binance", fetch_binance_candles), ("gate", fetch_gate_candles)):
            try:
                candles = fetcher(sym, interval=interval, limit=85)
                sc = score_orderly_downtrend(candles, sym, exchange)
                if sc is not None:
                    results.append(sc)
            except Exception as exc:
                print(f"[WARN] {exchange}:{sym} skipped -> {exc}")
            time.sleep(delay_sec)

    return sorted(results, key=lambda x: x.composite_score, reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orderly downtrend & 10-SMA scanner.")
    parser.add_argument("--mock", action="store_true", help="Run using synthetic fake data.")
    parser.add_argument("--interval", default="1d", help="Candle interval (default: 1d).")
    parser.add_argument(
        "--symbols",
        default="BTCUSDT,ETHUSDT,SOLUSDT,ONEUSDT,ZETAUSDT",
        help="Comma-separated symbols.",
    )
    parser.add_argument("--output", default="scan_results.json", help="Output JSON path.")
    args = parser.parse_args()

    sym_list = [s.strip() for s in args.symbols.split(",") if s.strip()]
    scores = run_scan(sym_list, mock=args.mock, interval=args.interval)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump([s.__dict__ for s in scores], f, indent=2)

    print(f"Scored {len(scores)} series -> saved to {args.output}")
    for s in scores:
        print(
            f"  match={str(s.is_match):5s} | {s.exchange:12s} | {s.symbol:18s} | "
            f"score={s.composite_score:6.3f} | slope={s.log_slope_per_bar:+.5f} | "
            f"R2={s.log_r2:.3f} | sm10={s.sma10_smoothness:.3f} | rng={s.tight_range_ratio:.3f}"
        )


if __name__ == "__main__":
    main()
