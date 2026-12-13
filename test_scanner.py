import math
import unittest
from unittest.mock import patch

from scanner import (
    Candle,
    extract_qualifying_coins,
    fetch_binance_candles,
    fetch_gate_candles,
    generate_fake_candles,
    sanitize_candles,
    score_orderly_downtrend,
)


def _make_alternating_chop(n: int = 100) -> list[Candle]:
    """Deterministic sawtooth/whipsaw series with wide recent ranges over 60 bars."""
    start_ts = 1_760_000_000_000
    day_ms = 86_400_000
    price = 0.25
    out: list[Candle] = []
    for i in range(n):
        swing = 0.055 if (i % 2 == 0) else -0.050
        if i >= n - 60:
            swing = 0.075 if (i % 2 == 0) else -0.070
        open_px = price
        close_px = max(1e-6, open_px * math.exp(swing))
        pad = 0.08 if i >= n - 60 else 0.02
        high_px = max(open_px, close_px) * (1.0 + pad)
        low_px = max(1e-7, min(open_px, close_px) * (1.0 - pad))
        out.append(
            Candle(
                ts=start_ts + i * day_ms,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=100_000.0,
            )
        )
        price = close_px
    return out


class TestOrderlyDowntrendScanner(unittest.TestCase):
    def test_orderly_downtrend_60d_scores_higher_than_chop_and_uptrend(self):
        walkdown = score_orderly_downtrend(
            generate_fake_candles(100, "orderly_downtrend", seed=11),
            "TEST_DOWN_USDT",
            "fake",
            window=60,
        )
        chop = score_orderly_downtrend(
            _make_alternating_chop(100),
            "TEST_CHOP_USDT",
            "fake",
            window=60,
        )
        up = score_orderly_downtrend(
            generate_fake_candles(100, "uptrend", seed=33),
            "TEST_UP_USDT",
            "fake",
            window=60,
        )

        self.assertIsNotNone(walkdown)
        self.assertIsNotNone(chop)
        self.assertIsNotNone(up)
        assert walkdown is not None and chop is not None and up is not None

        self.assertTrue(walkdown.is_match)
        self.assertFalse(chop.is_match)
        self.assertFalse(up.is_match)
        self.assertLess(walkdown.log_slope_per_bar, 0.0)
        self.assertGreater(walkdown.log_r2, 0.80)
        self.assertGreater(walkdown.composite_score, chop.composite_score)
        self.assertGreater(walkdown.composite_score, up.composite_score)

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

    def test_sanitize_drops_bad_candles_and_handles_short_series(self):
        bad = [
            Candle(ts=1000, open=0.0, high=1.0, low=0.5, close=0.8, volume=10),
            Candle(ts=2000, open=1.0, high=0.9, low=0.5, close=0.8, volume=10),
            Candle(ts=3000, open=1.0, high=1.2, low=0.8, close=1.1, volume=10),
        ]
        cleaned = sanitize_candles(bad)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0].ts, 3000)
        self.assertIsNone(score_orderly_downtrend(cleaned, "SHORT", "fake", window=60))

    def test_binance_and_gate_payload_parsing(self):
        fake_binance = [
            [1760000000000, "0.10", "0.12", "0.09", "0.11", "500.0"],
            [1760086400000, "0.11", "0.115", "0.085", "0.095", "400.0"],
        ]
        fake_gate = [
            {"t": "1760000000", "o": "0.10", "h": "0.12", "l": "0.09", "c": "0.11", "v": "1234.5"},
            {"t": "1760086400", "o": "0.11", "h": "0.115", "l": "0.085", "c": "0.095", "v": "987.6"},
        ]

        with patch("scanner._http_get_json", return_value=fake_binance):
            b_candles = fetch_binance_candles("ONEUSDT", interval="1d", limit=10)
        with patch("scanner._http_get_json", return_value=fake_gate):
            g_candles = fetch_gate_candles("ONE_USDT", interval="1d", limit=10)

        self.assertEqual(len(b_candles), 2)
        self.assertEqual(len(g_candles), 2)
        self.assertAlmostEqual(b_candles[1].close, 0.095)
        self.assertAlmostEqual(g_candles[1].close, 0.095)


if __name__ == "__main__":
    unittest.main()
