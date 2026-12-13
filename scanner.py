import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

COINGECKO_MARKETS_URL = "https://api.coingecko.com/api/v3/coins/markets"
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
    coingecko_id: str
    exchange: str
    window_bars: int
    market_cap_usd: float
    log_slope_per_bar: float
    log_r2: float
    efficiency_ratio: float
    sma10_smoothness: float
    below_sma10_ratio: float
    tight_range_ratio: float
    composite_score: float
    is_match: bool


@dataclass
class BacktestEvent:
    symbol: str
    coingecko_id: str
    exchange: str
    signal_ts: int
    market_cap_usd: float
    log_slope_per_bar: float
    log_r2: float
    sma10_smoothness: float
    tight_range_ratio: float
    composite_score: float
    fwd_ret_5: Optional[float]
    fwd_ret_15: Optional[float]
    fwd_max_dd_15: Optional[float]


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
    coingecko_id: str = "",
    window: int = 60,
    baseline_window: int = 90,
    min_r2: float = 0.60,
    min_below_sma10: float = 0.65,
    max_tight_range_ratio: float = 1.20,
    market_cap_usd: float = 0.0,
) -> Optional[PatternScore]:
    """
    Quantify orderly bearish drift over `window` bars (default 60 daily bars):
      1) Negative log-price slope + R^2 + efficiency ratio
      2) Smoothness of 10-SMA via second differences of log(SMA10)
      3) Tight range relative to longer baseline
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

    is_downtrend = slope < -0.0008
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
        coingecko_id=coingecko_id,
        exchange=exchange,
        window_bars=window,
        market_cap_usd=round(market_cap_usd, 2),
        log_slope_per_bar=round(slope, 6),
        log_r2=round(r2, 4),
        efficiency_ratio=round(eff_ratio, 4),
        sma10_smoothness=round(sma10_smoothness, 4),
        below_sma10_ratio=round(below_sma10_ratio, 4),
        tight_range_ratio=round(tight_range_ratio, 4),
        composite_score=round(composite, 4),
        is_match=is_match,
    )


def backtest_orderly_downtrend(
    candles: List[Candle],
    symbol: str,
    exchange: str,
    coingecko_id: str = "",
    market_cap_usd: float = 0.0,
    window: int = 60,
    baseline_window: int = 90,
    step: int = 5,
) -> List[BacktestEvent]:
    """Slide across historical candle slices and record forward returns when `is_match` fires."""
    clean = sanitize_candles(candles)
    min_hist = max(window + 10, baseline_window, 20)
    events: List[BacktestEvent] = []
    if len(clean) <= min_hist or step < 1:
        return events

    for end_idx in range(min_hist, len(clean), step):
        sub = clean[:end_idx]
        sc = score_orderly_downtrend(
            sub,
            symbol=symbol,
            exchange=exchange,
            coingecko_id=coingecko_id,
            window=window,
            baseline_window=baseline_window,
            market_cap_usd=market_cap_usd,
        )
        if sc is None or not sc.is_match:
            continue

        entry_px = clean[end_idx - 1].close
        fwd_5: Optional[float] = None
        if end_idx + 5 <= len(clean):
            fwd_5 = round((clean[end_idx + 4].close / entry_px) - 1.0, 4)

        fwd_15: Optional[float] = None
        fwd_dd_15: Optional[float] = None
        if end_idx + 15 <= len(clean):
            slice_15 = clean[end_idx : end_idx + 15]
            fwd_15 = round((slice_15[-1].close / entry_px) - 1.0, 4)
            min_low = min(c.low for c in slice_15)
            fwd_dd_15 = round((min_low / entry_px) - 1.0, 4)

        events.append(
            BacktestEvent(
                symbol=symbol,
                coingecko_id=coingecko_id,
                exchange=exchange,
                signal_ts=clean[end_idx - 1].ts,
                market_cap_usd=round(market_cap_usd, 2),
                log_slope_per_bar=sc.log_slope_per_bar,
                log_r2=sc.log_r2,
                sma10_smoothness=sc.sma10_smoothness,
                tight_range_ratio=sc.tight_range_ratio,
                composite_score=sc.composite_score,
                fwd_ret_5=fwd_5,
                fwd_ret_15=fwd_15,
                fwd_max_dd_15=fwd_dd_15,
            )
        )

    return events


def _http_get_json(
    url: str,
    params: Optional[Dict[str, object]] = None,
    extra_headers: Optional[Dict[str, str]] = None,
    max_retries: int = 4,
) -> object:
    full_url = f"{url}?{urlencode(params)}" if params else url
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; OrderlyTrendScanner/1.0)",
        "Accept": "application/json",
    }
    if extra_headers:
        headers.update(extra_headers)

    for attempt in range(max_retries + 1):
        req = Request(full_url, headers=headers)
        try:
            with urlopen(req, timeout=20) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body)
        except HTTPError as exc:
            retry_after_hdr = exc.headers.get("Retry-After") if exc.headers else None
            retry_after = _to_float(retry_after_hdr)
            if exc.code in (418, 429, 500, 502, 503, 504) and attempt < max_retries:
                sleep_s = (
                    max(retry_after, 3.0)
                    if retry_after is not None
                    else (2.5 ** attempt) + random.uniform(0.4, 1.2)
                )
                time.sleep(min(sleep_s, 45.0))
                continue
            raise RuntimeError(f"HTTP {exc.code} from {full_url}") from exc
        except (URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            if attempt < max_retries:
                time.sleep((1.5 ** attempt) + random.uniform(0.2, 0.6))
                continue
            raise RuntimeError(f"Network/JSON error for {full_url}: {exc}") from exc

    raise RuntimeError(f"Exhausted retries for {full_url}")


def extract_qualifying_coins(
    pages: List[object],
    min_market_cap: float = 1_000_000.0,
    max_coins: int = 60,
) -> List[Tuple[str, str, float]]:
    """
    Parse CoinGecko /coins/markets pages ordered by market_cap_desc.
    Stops once a page contains coins below `min_market_cap`.
    """
    stable_tickers = {"USDT", "USDC", "FDUSD", "DAI", "TUSD", "USDP", "BUSD", "EURC"}
    found: List[Tuple[str, str, float]] = []

    for data in pages:
        if not isinstance(data, list) or not data:
            break

        hit_below_threshold = False
        for row in data:
            if not isinstance(row, dict):
                continue
            mcap = _to_float(row.get("market_cap"))
            if mcap is None or mcap < min_market_cap:
                hit_below_threshold = True
                continue
            sym = str(row.get("symbol", "")).strip().upper()
            cg_id = str(row.get("id", "")).strip()
            if not sym or not cg_id or sym in stable_tickers:
                continue
            found.append((sym, cg_id, mcap))
            if len(found) >= max_coins:
                return found

        if hit_below_threshold:
            break

    return found


def discover_coingecko_coins(
    min_market_cap: float = 1_000_000.0,
    max_coins: int = 60,
    max_pages: int = 12,
    cg_api_key: Optional[str] = None,
) -> List[Tuple[str, str, float]]:
    """Fetch coins from CoinGecko /coins/markets with market_cap >= min_market_cap."""
    headers: Dict[str, str] = {}
    if cg_api_key:
        headers["x-cg-demo-api-key"] = cg_api_key

    pages: List[object] = []
    for page in range(1, max_pages + 1):
        data = _http_get_json(
            COINGECKO_MARKETS_URL,
            {
                "vs_currency": "usd",
                "order": "market_cap_desc",
                "per_page": 250,
                "page": page,
                "sparkline": "false",
            },
            extra_headers=headers,
        )
        if not isinstance(data, list) or not data:
            break
        pages.append(data)

        last_mcap = _to_float(data[-1].get("market_cap")) if isinstance(data[-1], dict) else None
        if last_mcap is None or last_mcap < min_market_cap:
            break

        time.sleep(2.5)

    return extract_qualifying_coins(pages, min_market_cap=min_market_cap, max_coins=max_coins)


def fetch_binance_candles(symbol: str, interval: str = "1d", limit: int = 240) -> List[Candle]:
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


def fetch_gate_candles(currency_pair: str, interval: str = "1d", limit: int = 240) -> List[Candle]:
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


def run_live_scan_and_backtest(
    symbols: List[str],
    discover: bool = True,
    min_market_cap: float = 1_000_000.0,
    max_coins: int = 60,
    window: int = 60,
    candle_limit: int = 240,
    interval: str = "1d",
    delay_sec: float = 0.35,
    cg_api_key: Optional[str] = None,
) -> Tuple[List[PatternScore], List[BacktestEvent]]:
    """Run live CoinGecko discovery + Binance/Gate.io scoring and historical backtest."""
    scores: List[PatternScore] = []
    backtest_events: List[BacktestEvent] = []
    coin_rows: List[Tuple[str, str, float]] = []

    if discover:
        try:
            coin_rows = discover_coingecko_coins(
                min_market_cap=min_market_cap,
                max_coins=max_coins,
                cg_api_key=cg_api_key,
            )
        except Exception as exc:
            print(f"[WARN] CoinGecko discovery failed -> {exc}")

    if not coin_rows:
        for raw_sym in symbols:
            clean_sym = raw_sym.upper().replace("/USDT", "").replace("_USDT", "").replace("USDT", "")
            if clean_sym:
                coin_rows.append((clean_sym, "", 0.0))

    seen: Set[Tuple[str, str]] = set()
    limit = max(candle_limit, window + 60)
    baseline_win = max(90, window + 30)

    for ticker, cg_id, mcap in coin_rows:
        candidates = [
            ("binance", f"{ticker}USDT", fetch_binance_candles),
            ("gate", f"{ticker}_USDT", fetch_gate_candles),
        ]
        for exchange, pair, fetcher in candidates:
            key = (exchange, pair)
            if key in seen:
                continue
            seen.add(key)
            try:
                candles = fetcher(pair, interval=interval, limit=limit)
                sc = score_orderly_downtrend(
                    candles,
                    pair,
                    exchange,
                    coingecko_id=cg_id,
                    window=window,
                    baseline_window=baseline_win,
                    market_cap_usd=mcap,
                )
                if sc is not None:
                    scores.append(sc)

                bt = backtest_orderly_downtrend(
                    candles,
                    symbol=pair,
                    exchange=exchange,
                    coingecko_id=cg_id,
                    market_cap_usd=mcap,
                    window=window,
                    baseline_window=baseline_win,
                )
                backtest_events.extend(bt)
            except Exception as exc:
                print(f"[WARN] {exchange}:{pair} skipped -> {exc}")
            time.sleep(delay_sec)

    scores.sort(key=lambda x: x.composite_score, reverse=True)
    backtest_events.sort(key=lambda x: x.signal_ts, reverse=True)
    return scores, backtest_events


def main() -> None:
    parser = argparse.ArgumentParser(description="Live CoinGecko mcap + 60-day downtrend scanner & backtester.")
    parser.add_argument(
        "--no-discover",
        action="store_true",
        help="Skip CoinGecko discovery and use --symbols directly.",
    )
    parser.add_argument(
        "--min-market-cap",
        type=float,
        default=1_000_000.0,
        help="Minimum market cap in USD from CoinGecko (default: 1000000).",
    )
    parser.add_argument(
        "--max-coins",
        type=int,
        default=60,
        help="Maximum CoinGecko coins to test per run (default: 60).",
    )
    parser.add_argument("--window", type=int, default=60, help="Lookback window in bars (default: 60).")
    parser.add_argument(
        "--candle-limit",
        type=int,
        default=240,
        help="Historical candles per pair for live scan + backtest (default: 240).",
    )
    parser.add_argument("--interval", default="1d", help="Candle interval (default: 1d).")
    parser.add_argument(
        "--symbols",
        default="BTC,ETH,SOL,ONE,ZETA",
        help="Comma-separated fallback/custom tickers.",
    )
    parser.add_argument("--output", default="scan_results.json", help="Live scan JSON output path.")
    parser.add_argument(
        "--backtest-output",
        default="backtest_results.json",
        help="Historical backtest JSON output path.",
    )
    args = parser.parse_args()

    cg_key = os.environ.get("COINGECKO_DEMO_API_KEY") or os.environ.get("COINGECKO_API_KEY")
    sym_list = [s.strip() for s in args.symbols.split(",") if s.strip()]

    scores, bt_events = run_live_scan_and_backtest(
        symbols=sym_list,
        discover=not args.no_discover,
        min_market_cap=args.min_market_cap,
        max_coins=args.max_coins,
        window=args.window,
        candle_limit=args.candle_limit,
        interval=args.interval,
        cg_api_key=cg_key,
    )

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump([s.__dict__ for s in scores], f, indent=2)

    with open(args.backtest_output, "w", encoding="utf-8") as f:
        json.dump([e.__dict__ for e in bt_events], f, indent=2)

    matches = [s for s in scores if s.is_match]
    print(f"Live scan: {len(scores)} series ({len(matches)} matches) -> {args.output}")
    print(f"Backtest: {len(bt_events)} historical signal events -> {args.backtest_output}")
    for s in scores[:25]:
        print(
            f"  match={str(s.is_match):5s} | {s.exchange:7s} | {s.symbol:14s} | "
            f"mcap={s.market_cap_usd:13.0f} | score={s.composite_score:6.3f} | "
            f"slope={s.log_slope_per_bar:+.5f} | R2={s.log_r2:.3f} | "
            f"sm10={s.sma10_smoothness:.3f} | rng={s.tight_range_ratio:.3f}"
        )


if __name__ == "__main__":
    main()
