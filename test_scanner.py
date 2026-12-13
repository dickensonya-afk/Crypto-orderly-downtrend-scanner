import math
import unittest
from unittest.mock import patch

from scanner import (
    Candle,
    backtest_orderly_downtrend,
    extract_qualifying_coins,
    fetch_binance_candles,
    fetch_gate_candles,
    sanitize_candles,
    score_orderly_downtrend,
)


def _series_smooth_downtrend(n: int = 160) -> list[Candle]:
    start_ts = 1_750_000_000_000
    day_ms = 86_400_000
    price = 1.0
    out: list[Candle] = []
    for i in range(n):
        ret = -0.011 + 0.002 * math.sin(i * 0.4)
        open_px = price
        close_px = max(1e-6, open_px * math.exp(ret))
        high_px = max(open_px, close_px) * 1.008
        low_px = min(open_px, close_px) * 0.992
        out.append(Candle(ts=start_ts + i * day_ms, open=open_px, high=high_px, low=low_px, close=close_px, volume=250_000.0))
        price = close_px
    return out


def _series_chop(n: int = 160) -> list[Candle]:
    start_ts = 1_750_000_000_000
    day_ms = 86_400_000
    price = 1.0
    out: list[Candle] = []
    for i in range(n):
        swing = 0.065 if (i % 2 == 0) else -0.060
        open_px = price
        close_px = max(1e-6, open_px * math.exp(swing))
        high_px = max(open_px, close_px) * 1.07
        low_px = min(open_px, close_px) * 0.93
        out.append(Candle(ts=start_ts + i * day_ms, open=open_px, high=high_px, low=low_px, close=close_px, volume=250_000.0))
        price = close_px
    return out


class TestRealScannerAndBacktest(unittest.TestCase):
    def test_downtrend_scores_higher_than_chop_and_backtests(self):
        down_candles = _series_smooth_downtrend(160)
        chop_candles = _series_chop(160)

        down_score = score_orderly_downtrend(down_candles, "TESTUSDT", "binance", window=60, market_cap_usd=5_000_000.0)
        chop_score = score_orderly_downtrend(chop_candles, "CHOPUSDT", "binance", window=60, market_cap_usd=5_000_000.0)

        self.assertIsNotNone(down_score)
        self.assertIsNotNone(chop_score)
        assert down_score is not None and chop_score is not None

        self.assertTrue(down_score.is_match)
        self.assertFalse(chop_score.is_match)
        self.assertGreater(down_score.composite_score, chop_score.composite_score)

        events = backtest_orderly_downtrend(down_candles, "TESTUSDT", "binance", market_cap_usd=5_000_000.0, window=60, step=10)
        self.assertGreater(len(events), 0)
        self.assertIsNotNone(events[0].fwd_ret_5)

    def test_coingecko_market_cap_filter_and_stop(self):
        pages = [
            [
                {"id": "tether", "symbol": "usdt", "market_cap": 120_000_000_000},
                {"id": "harmony", "symbol": "one", "market_cap": 45_000_000},
                {"id": "micro-coin", "symbol": "mic", "market_cap": 500_000},
            ],
            [
                {"id": "should-not-reach", "symbol": "snr", "market_cap": 900_000_000},
            ],
        ]
        coins = extract_qualifying_coins(pages, min_market_cap=1_000_000.0, max_coins=10)
        self.assertEqual(coins, [("ONE", "harmony", 45_000_000.0)])

    def test_sanitize_and_exchange_parsers(self):
        bad = [
            Candle(ts=1000, open=0.0, high=1.0, low=0.5, close=0.8, volume=10),
            Candle(ts=2000, open=1.0, high=0.9, low=0.5, close=0.8, volume=10),
            Candle(ts=3000, open=1.0, high=1.2, low=0.8, close=1.1, volume=10),
        ]
        self.assertEqual(len(sanitize_candles(bad)), 1)

        fake_binance = [[1760000000000, "0.10", "0.12", "0.09", "0.11", "500.0"]]
        fake_gate = [{"t": "1760000000", "o": "0.10", "h": "0.12", "l": "0.09", "c": "0.11", "v": "1234.5"}]

        with patch("scanner._http_get_json", return_value=fake_binance):
            self.assertEqual(len(fetch_binance_candles("ONEUSDT", limit=10)), 1)
        with patch("scanner._http_get_json", return_value=fake_gate):
            self.assertEqual(len(fetch_gate_candles("ONE_USDT", limit=10)), 1)


if __name__ == "__main__":
    unittest.main()
