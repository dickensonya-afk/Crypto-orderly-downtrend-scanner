import unittest
from unittest.mock import patch

from scanner import (
    Candle,
    fetch_binance_candles,
    fetch_gate_candles,
    generate_fake_candles,
    sanitize_candles,
    score_orderly_downtrend,
)


class TestOrderlyDowntrendScanner(unittest.TestCase):
    def test_orderly_downtrend_scores_higher_than_chop_and_uptrend(self):
        walkdown = score_orderly_downtrend(
            generate_fake_candles(80, "orderly_downtrend", seed=11),
            "TEST_DOWN_USDT",
            "fake",
        )
        chop = score_orderly_downtrend(
            generate_fake_candles(80, "choppy_whipsaw", seed=22),
            "TEST_CHOP_USDT",
            "fake",
        )
        up = score_orderly_downtrend(
            generate_fake_candles(80, "uptrend", seed=33),
            "TEST_UP_USDT",
            "fake",
        )

        self.assertIsNotNone(walkdown)
        self.assertIsNotNone(chop)
        self.assertIsNotNone(up)
        assert walkdown is not None and chop is not None and up is not None

        self.assertTrue(walkdown.is_match)
        self.assertFalse(chop.is_match)
        self.assertFalse(up.is_match)
        self.assertLess(walkdown.log_slope_per_bar, 0.0)
        self.assertGreater(walkdown.log_r2, 0.85)
        self.assertGreater(walkdown.composite_score, chop.composite_score)
        self.assertGreater(walkdown.composite_score, up.composite_score)

    def test_sanitize_drops_bad_candles_and_handles_short_series(self):
        bad = [
            Candle(ts=1000, open=0.0, high=1.0, low=0.5, close=0.8, volume=10),
            Candle(ts=2000, open=1.0, high=0.9, low=0.5, close=0.8, volume=10),
            Candle(ts=3000, open=1.0, high=1.2, low=0.8, close=1.1, volume=10),
        ]
        cleaned = sanitize_candles(bad)
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0].ts, 3000)
        self.assertIsNone(score_orderly_downtrend(cleaned, "SHORT", "fake"))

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
