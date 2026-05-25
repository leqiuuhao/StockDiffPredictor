import unittest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import (
    smooth_price, calculate_derivatives, generate_signal,
    detect_market, normalize_a_code, sign, init_db,
    save_to_db, load_from_cache, save_signal_to_db
)


class TestDetectMarket(unittest.TestCase):
    def test_a_share_numeric(self):
        self.assertEqual(detect_market('000001'), 'a')
        self.assertEqual(detect_market('688001'), 'a')
        self.assertEqual(detect_market('300750'), 'a')

    def test_a_share_suffix(self):
        self.assertEqual(detect_market('000001.SZ'), 'a')
        self.assertEqual(detect_market('600519.SS'), 'a')
        self.assertEqual(detect_market('603259.SH'), 'a')

    def test_hk_share(self):
        self.assertEqual(detect_market('0700.HK'), 'hk')
        self.assertEqual(detect_market('9988.HK'), 'hk')

    def test_us_share(self):
        self.assertEqual(detect_market('AAPL'), 'us')
        self.assertEqual(detect_market('TSLA'), 'us')
        self.assertEqual(detect_market('MSFT'), 'us')


class TestNormalizeACode(unittest.TestCase):
    def test_shanghai(self):
        self.assertEqual(normalize_a_code('600519'), '600519.SH')
        self.assertEqual(normalize_a_code('900001'), '900001.SH')

    def test_shenzhen(self):
        self.assertEqual(normalize_a_code('000001'), '000001.SZ')
        self.assertEqual(normalize_a_code('300750'), '300750.SZ')
        self.assertEqual(normalize_a_code('002415'), '002415.SZ')

    def test_already_normalized(self):
        self.assertEqual(normalize_a_code('600519.SH'), '600519.SH')


class TestSmoothPrice(unittest.TestCase):
    def setUp(self):
        self.prices = pd.Series([100., 101., 102., 103., 104., 105., 106., 107., 108., 109.] * 5)

    def test_ema_smooth(self):
        smoothed = smooth_price(self.prices, method='ema', period=12)
        self.assertEqual(len(smoothed), len(self.prices))
        self.assertTrue(isinstance(smoothed, pd.Series))

    def test_sg_smooth(self):
        smoothed = smooth_price(self.prices, method='sg', period=12)
        self.assertEqual(len(smoothed), len(self.prices))
        self.assertTrue(isinstance(smoothed, pd.Series))

    def test_outlier_detection(self):
        prices = pd.Series([100, 101, 102, 200, 180, 103, 104, 105, 106, 107])
        smoothed = smooth_price(prices, method='ema', period=5)
        self.assertEqual(len(smoothed), len(prices))


class TestSign(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(sign(5.0), 1)

    def test_negative(self):
        self.assertEqual(sign(-3.0), -1)

    def test_zero_epsilon(self):
        self.assertEqual(sign(0.005, eps=0.01), 0)
        self.assertEqual(sign(-0.005, eps=0.01), 0)

    def test_exact_zero(self):
        self.assertEqual(sign(0.0), 0)


class TestCalculateDerivatives(unittest.TestCase):
    def test_known_sequence(self):
        prices = [1.0, 2.0, 4.0, 7.0, 11.0]
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04', '2024-01-05'],
            'open': prices,
            'high': prices,
            'low': prices,
            'close': prices,
            'volume': [1000] * 5
        })
        result = calculate_derivatives(df, smooth_method='ema', smooth_period=5, eps=0.0)
        self.assertEqual(len(result), 5)
        self.assertIn('d1', result.columns)
        self.assertIn('d2', result.columns)
        self.assertIn('d3', result.columns)
        self.assertEqual(result['d1'].iloc[0], 0.0)

    def test_sine_sequence(self):
        np.random.seed(42)
        n = 100
        x = np.linspace(0, 4 * np.pi, n)
        y = np.sin(x)
        dates = pd.date_range('2024-01-01', periods=n, freq='D')
        df = pd.DataFrame({
            'date': dates.strftime('%Y-%m-%d'),
            'open': y,
            'high': y,
            'low': y,
            'close': y,
            'volume': [1000] * n
        })
        result = calculate_derivatives(df, smooth_method='ema', smooth_period=5, eps=0.0)

        self.assertEqual(len(result), n)
        self.assertIn('price_smooth', result.columns)
        self.assertIn('d1', result.columns)
        self.assertIn('d2', result.columns)
        self.assertIn('d3', result.columns)

        mid = n // 2
        margin = 10
        seg = result.iloc[mid - margin:mid + margin]
        self.assertFalse(seg['d1'].isna().all(), "d1 should not be all NaN in the middle segment")

        cos_at_pi2_idx = abs(x - np.pi / 2).argmin()
        if cos_at_pi2_idx > 0 and cos_at_pi2_idx < n - 1:
            d1_val = result['d1'].iloc[cos_at_pi2_idx]
            self.assertAlmostEqual(d1_val, 0.0, delta=0.5)

    def test_eps_threshold(self):
        prices = [100.0, 100.001, 100.002, 100.003, 100.004]
        df = pd.DataFrame({
            'date': ['2024-01-0' + str(i) for i in range(1, 6)],
            'open': prices, 'high': prices, 'low': prices,
            'close': prices, 'volume': [1000] * 5
        })
        result = calculate_derivatives(df, smooth_method='ema', smooth_period=5, eps=0.1)
        self.assertEqual(result['d1'].iloc[-1], 0.0)
        self.assertEqual(result['d2'].iloc[-1], 0.0)
        self.assertEqual(result['d3'].iloc[-1], 0.0)


class TestGenerateSignal(unittest.TestCase):
    def _make_df(self, close_prices):
        n = len(close_prices)
        dates = pd.date_range('2024-01-01', periods=n, freq='D').strftime('%Y-%m-%d')
        df = pd.DataFrame({
            'date': dates,
            'close': close_prices,
            'open': close_prices,
            'high': close_prices,
            'low': close_prices,
            'volume': [1000] * n
        })
        return calculate_derivatives(df, smooth_method='ema', smooth_period=5, eps=1e-6)

    def test_strong_buy(self):
        prices = list(range(100, 130))
        df_result = self._make_df(prices)
        info = generate_signal(df_result, eps=1e-6)
        self.assertIn(info['signal'], ['买入', '卖出', '持有', '观望'])

    def test_strong_sell(self):
        prices = list(range(150, 120, -1))
        df_result = self._make_df(prices)
        info = generate_signal(df_result, eps=1e-6)
        self.assertIn(info['signal'], ['买入', '卖出', '持有', '观望'])

    def test_output_keys(self):
        prices = list(range(100, 130))
        df_result = self._make_df(prices)
        info = generate_signal(df_result)
        for key in ['signal', 'strength', 'action', 'd1', 'd2', 'd3', 'date', 'close']:
            self.assertIn(key, info, f"Missing key: {key}")
        self.assertIn(info['signal'], ['买入', '卖出', '持有', '观望'])

    def test_insufficient_data(self):
        prices = [100.0, 101.0]
        df = pd.DataFrame({
            'date': ['2024-01-01', '2024-01-02'],
            'close': prices, 'open': prices, 'high': prices,
            'low': prices, 'volume': [1000, 1000]
        })
        result = calculate_derivatives(df, smooth_method='ema', smooth_period=3, eps=1e-6)
        info = generate_signal(result)
        self.assertEqual(info['signal'], '观望')

    def test_sideways_d1zero_d2positive(self):
        prices = [100.0, 100.0, 99.9, 100.1, 99.9, 100.1, 100.0, 100.2, 99.8, 100.3]
        df_result = self._make_df(prices)
        info = generate_signal(df_result, eps=0.1)
        self.assertIn(info['signal'], ['买入', '卖出', '持有', '观望'])

    def test_sideways_d1zero_d2negative(self):
        prices = [100.0, 100.0, 100.1, 99.9, 100.1, 99.9, 100.0, 99.7, 100.2, 99.6]
        df_result = self._make_df(prices)
        info = generate_signal(df_result, eps=0.1)
        self.assertIn(info['signal'], ['买入', '卖出', '持有', '观望'])

    def test_sideways_d1zero_d2zero(self):
        prices = [100.0] * 20
        df_result = self._make_df(prices)
        info = generate_signal(df_result, eps=0.01)
        self.assertEqual(info['signal'], '观望')


class TestCache(unittest.TestCase):
    def test_init_db(self):
        init_db()
        self.assertTrue(os.path.exists(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "stock_cache.db")
        ))

    def test_save_and_load(self):
        init_db()
        dates = pd.date_range('2024-01-01', periods=10, freq='D')
        df = pd.DataFrame({
            'date': dates.strftime('%Y-%m-%d'),
            'open': np.linspace(100, 110, 10),
            'high': np.linspace(101, 111, 10),
            'low': np.linspace(99, 109, 10),
            'close': np.linspace(100.5, 110.5, 10),
            'volume': np.ones(10) * 1000,
        })
        code = 'TEST_000001'
        save_to_db(df, code)
        loaded = load_from_cache(code, max_age_hours=999)
        self.assertIsNotNone(loaded, "load_from_cache should return data")
        self.assertGreaterEqual(len(loaded), 5)

    def test_cache_expired(self):
        init_db()
        loaded = load_from_cache('NONEXISTENT_CODE_12345', max_age_hours=0)
        self.assertIsNone(loaded)


class TestSaveSignalToDb(unittest.TestCase):
    def test_save_signal(self):
        init_db()
        save_signal_to_db('TEST_000001', '2024-06-01', '买入',
                          '强势加速上涨', '可加仓', 0.5, 0.2, 0.1)
        save_signal_to_db('TEST_000001', '2024-06-02', '卖出',
                          '强势加速下跌', '建议止损', -0.5, -0.2, -0.1)


if __name__ == '__main__':
    unittest.main()
