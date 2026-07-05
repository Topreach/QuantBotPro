"""
Feature Engineering Pipeline
============================
Generates 60+ features from raw market data for regime detection and
conditional expectation models.

Feature Categories:
1. Price-based features (returns, volatility, momentum)
2. Volume-based features (volume profile, volume-weighted)
3. Microstructure features (spread, order book imbalance)
4. Technical indicators (RSI, MACD, Bollinger Bands)
5. Cross-sectional features (relative strength)
6. Regime probability features (from Bayesian GMM)
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import jit

logger = logging.getLogger(__name__)


@jit(nopython=True)
def _rolling_sum(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling sum using Numba."""
    result = np.zeros_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result[i] = np.sum(values[start:i + 1])
    return result


@jit(nopython=True)
def _rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling mean using Numba."""
    result = np.zeros_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result[i] = np.mean(values[start:i + 1])
    return result


@jit(nopython=True)
def _rolling_std(values: np.ndarray, window: int) -> np.ndarray:
    """Fast rolling std using Numba."""
    result = np.zeros_like(values)
    for i in range(len(values)):
        start = max(0, i - window + 1)
        result[i] = np.std(values[start:i + 1])
    return result


class FeatureEngine:
    """
    Generates features from OHLCV and tick data.
    
    Usage:
        engine = FeatureEngine(config)
        features = engine.compute_features(df)
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.lookback_windows = self.config.get("lookback_windows", [5, 10, 20, 50, 100, 200])
        self.include_technical = self.config.get("include_technical", True)
        self.include_microstructure = self.config.get("include_microstructure", True)
        self.include_regime_probs = self.config.get("include_regime_probs", True)
        
        # Cache for computed features
        self._feature_cache: Dict[str, pd.DataFrame] = {}
    
    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all features from OHLCV DataFrame.
        
        Args:
            df: DataFrame with columns ['open', 'high', 'low', 'close', 'volume']
                and DatetimeIndex.
        
        Returns:
            DataFrame with all computed features.
        """
        if df.empty:
            return pd.DataFrame()
        
        features = pd.DataFrame(index=df.index)
        
        # 1. Price-based features
        self._add_price_features(df, features)
        
        # 2. Volume-based features
        self._add_volume_features(df, features)
        
        # 3. Technical indicators
        if self.include_technical:
            self._add_technical_features(df, features)
        
        # 4. Microstructure features
        if self.include_microstructure and all(
            col in df.columns for col in ['bid', 'ask', 'bid_size', 'ask_size']
        ):
            self._add_microstructure_features(df, features)
        
        # 5. Cross-sectional features (if multiple symbols)
        # Handled separately in the strategy selector
        
        # Clean up: drop NaN rows, replace inf
        features = features.replace([np.inf, -np.inf], np.nan)
        
        return features
    
    def _add_price_features(self, df: pd.DataFrame, features: pd.DataFrame):
        """Add price-based features."""
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        
        # Returns
        features['return_1'] = df['close'].pct_change(1)
        features['return_5'] = df['close'].pct_change(5)
        features['return_10'] = df['close'].pct_change(10)
        features['return_20'] = df['close'].pct_change(20)
        
        # Log returns
        log_close = np.log(close)
        features['log_return_1'] = np.diff(log_close, prepend=log_close[0])
        
        # Volatility (rolling standard deviation of returns)
        returns = features['return_1'].values
        for window in self.lookback_windows:
            if window > 1:
                vol = pd.Series(_rolling_std(returns, window), index=df.index)
                features[f'volatility_{window}'] = vol
                
                # Volatility ratio (short-term / long-term)
                if window >= 20:
                    short_vol = _rolling_std(returns, 5)
                    features[f'vol_ratio_{window}'] = pd.Series(
                        short_vol / np.maximum(vol.values, 1e-10), index=df.index
                    )
        
        # Price position within range
        range_10 = df['high'].rolling(10).max() - df['low'].rolling(10).min()
        features['price_position_10'] = (close - df['low'].rolling(10).min()) / np.maximum(range_10.values, 1e-10)
        
        range_20 = df['high'].rolling(20).max() - df['low'].rolling(20).min()
        features['price_position_20'] = (close - df['low'].rolling(20).min()) / np.maximum(range_20.values, 1e-10)
        
        # High-Low ratio
        features['high_low_ratio'] = high / np.maximum(low, 1e-10)
        
        # Close relative to High-Low
        features['close_position'] = (close - low) / np.maximum(high - low, 1e-10)
        
        # Price acceleration (2nd derivative)
        features['acceleration'] = features['return_1'].diff()
    
    def _add_volume_features(self, df: pd.DataFrame, features: pd.DataFrame):
        """Add volume-based features."""
        volume = df['volume'].values
        close = df['close'].values
        
        # Dollar volume
        features['dollar_volume'] = close * volume
        
        # Volume change
        features['volume_change_1'] = df['volume'].pct_change(1)
        features['volume_change_5'] = df['volume'].pct_change(5)
        
        # Volume relative to moving average
        for window in self.lookback_windows:
            vol_ma = _rolling_mean(volume, window)
            features[f'volume_ratio_{window}'] = pd.Series(
                volume / np.maximum(vol_ma, 1e-10), index=df.index
            )
        
        # Volume price trend (VPT)
        vpt = np.zeros_like(close)
        for i in range(1, len(close)):
            if close[i-1] > 0:
                vpt[i] = vpt[i-1] + volume[i] * (close[i] - close[i-1]) / close[i-1]
        features['vpt'] = vpt
        
        # On-Balance Volume (OBV)
        obv = np.zeros_like(volume)
        for i in range(1, len(close)):
            if close[i] > close[i-1]:
                obv[i] = obv[i-1] + volume[i]
            elif close[i] < close[i-1]:
                obv[i] = obv[i-1] - volume[i]
            else:
                obv[i] = obv[i-1]
        features['obv'] = obv
        features['obv_change'] = pd.Series(np.diff(obv, prepend=obv[0]), index=df.index)
        
        # Volume-weighted average price (VWAP)
        cumul_vwap = np.cumsum(close * volume) / np.maximum(np.cumsum(volume), 1e-10)
        features['vwap'] = cumul_vwap
        features['vwap_distance'] = (close - cumul_vwap) / np.maximum(cumul_vwap, 1e-10)
    
    def _add_technical_features(self, df: pd.DataFrame, features: pd.DataFrame):
        """Add technical indicator features."""
        close = df['close'].values
        high = df['high'].values
        low = df['low'].values
        volume = df['volume'].values
        
        # RSI (Relative Strength Index)
        for window in [14, 21]:
            rsi = self._compute_rsi(close, window)
            features[f'rsi_{window}'] = rsi
            
            # RSI regime
            features[f'rsi_regime_{window}'] = pd.cut(
                rsi, bins=[-np.inf, 30, 50, 70, np.inf],
                labels=['oversold', 'bearish', 'bullish', 'overbought']
            ).astype(str)
        
        # MACD
        ema_12 = self._ema(close, 12)
        ema_26 = self._ema(close, 26)
        macd_line = ema_12 - ema_26
        signal_line = self._ema(macd_line, 9)
        features['macd'] = macd_line
        features['macd_signal'] = signal_line
        features['macd_histogram'] = macd_line - signal_line
        features['macd_cross'] = np.where(
            (macd_line > signal_line) & (np.roll(macd_line, 1) <= np.roll(signal_line, 1)), 1,
            np.where((macd_line < signal_line) & (np.roll(macd_line, 1) >= np.roll(signal_line, 1)), -1, 0)
        )
        
        # Bollinger Bands
        for window in [20, 50]:
            ma = _rolling_mean(close, window)
            std = _rolling_std(close, window)
            upper = ma + 2 * std
            lower = ma - 2 * std
            features[f'bb_upper_{window}'] = upper
            features[f'bb_lower_{window}'] = lower
            features[f'bb_width_{window}'] = (upper - lower) / np.maximum(ma, 1e-10)
            features[f'bb_position_{window}'] = (close - lower) / np.maximum(upper - lower, 1e-10)
        
        # ATR (Average True Range)
        tr = np.maximum(
            high - low,
            np.maximum(
                abs(high - np.roll(close, 1)),
                abs(low - np.roll(close, 1))
            )
        )
        features['atr_14'] = _rolling_mean(tr, 14)
        features['atr_21'] = _rolling_mean(tr, 21)
        features['atr_percent'] = features['atr_14'] / np.maximum(close, 1e-10) * 100
        
        # Stochastic Oscillator
        for window in [14, 21]:
            low_min = pd.Series(low).rolling(window).min().values
            high_max = pd.Series(high).rolling(window).max().values
            k = (close - low_min) / np.maximum(high_max - low_min, 1e-10) * 100
            features[f'stoch_k_{window}'] = k
            features[f'stoch_d_{window}'] = _rolling_mean(k, 3)
        
        # Money Flow Index (MFI)
        typical_price = (high + low + close) / 3
        money_flow = typical_price * volume
        positive_flow = np.where(typical_price > np.roll(typical_price, 1), money_flow, 0)
        negative_flow = np.where(typical_price < np.roll(typical_price, 1), money_flow, 0)
        for window in [14, 21]:
            pos_sum = _rolling_sum(positive_flow, window)
            neg_sum = _rolling_sum(negative_flow, window)
            mfi = 100 - (100 / (1 + pos_sum / np.maximum(neg_sum, 1e-10)))
            features[f'mfi_{window}'] = mfi
        
        # Williams %R
        for window in [14, 21]:
            low_min = pd.Series(low).rolling(window).min().values
            high_max = pd.Series(high).rolling(window).max().values
            williams_r = (high_max - close) / np.maximum(high_max - low_min, 1e-10) * -100
            features[f'williams_r_{window}'] = williams_r
        
        # Chaikin Money Flow (CMF)
        for window in [20, 50]:
            mfv = ((close - low) - (high - close)) / np.maximum(high - low, 1e-10) * volume
            cmf = _rolling_sum(mfv, window) / np.maximum(_rolling_sum(volume, window), 1e-10)
            features[f'cmf_{window}'] = cmf

        # Ichimoku Cloud (leading trend indicator)
        # Tenkan-sen (Conversion Line): (9-period high + 9-period low) / 2
        tenkan_high = pd.Series(high).rolling(9).max().values
        tenkan_low = pd.Series(low).rolling(9).min().values
        tenkan_sen = (tenkan_high + tenkan_low) / 2
        features['ichimoku_tenkan'] = tenkan_sen

        # Kijun-sen (Base Line): (26-period high + 26-period low) / 2
        kijun_high = pd.Series(high).rolling(26).max().values
        kijun_low = pd.Series(low).rolling(26).min().values
        kijun_sen = (kijun_high + kijun_low) / 2
        features['ichimoku_kijun'] = kijun_sen

        # Senkou Span A (Leading Span A): (Tenkan + Kijun) / 2, shifted forward 26 periods
        senkou_a = ((tenkan_sen + kijun_sen) / 2)
        features['ichimoku_senkou_a'] = senkou_a

        # Senkou Span B (Leading Span B): (52-period high + 52-period low) / 2, shifted forward 26 periods
        senkou_b_high = pd.Series(high).rolling(52).max().values
        senkou_b_low = pd.Series(low).rolling(52).min().values
        senkou_b = (senkou_b_high + senkou_b_low) / 2
        features['ichimoku_senkou_b'] = senkou_b

        # Chikou Span (Lagging Span): Close shifted backward 26 periods
        chikou_span = np.roll(close, -26)
        chikou_span[-26:] = np.nan
        features['ichimoku_chikou'] = chikou_span

        # Ichimoku cloud signals
        # Cloud thickness (volatility indicator)
        features['ichimoku_cloud_thickness'] = abs(senkou_a - senkou_b)
        # Price relative to cloud (1 = above, -1 = below, 0 = inside)
        features['ichimoku_cloud_position'] = np.where(
            close > np.maximum(senkou_a, senkou_b), 1,
            np.where(close < np.minimum(senkou_a, senkou_b), -1, 0)
        )
        # TK cross (Tenkan/Kijun cross: 1 = bullish, -1 = bearish, 0 = no cross)
        tk_cross = np.where(
            (tenkan_sen > kijun_sen) & (np.roll(tenkan_sen, 1) <= np.roll(kijun_sen, 1)), 1,
            np.where(
                (tenkan_sen < kijun_sen) & (np.roll(tenkan_sen, 1) >= np.roll(kijun_sen, 1)), -1, 0
            )
        )
        features['ichimoku_tk_cross'] = tk_cross

        # Keltner Channels (volatility-based envelope)
        for window in [20, 50]:
            # Exponential moving average of close
            kc_ma = self._ema(close, window)
            
            # Average True Range for channel width
            tr = np.maximum(
                high - low,
                np.maximum(
                    abs(high - np.roll(close, 1)),
                    abs(low - np.roll(close, 1))
                )
            )
            atr = _rolling_mean(tr, window)
            
            # Keltner channels: MA ± multiplier * ATR
            multiplier = 2.0
            kc_upper = kc_ma + multiplier * atr
            kc_lower = kc_ma - multiplier * atr
            
            features[f'kc_upper_{window}'] = kc_upper
            features[f'kc_lower_{window}'] = kc_lower
            features[f'kc_width_{window}'] = (kc_upper - kc_lower) / np.maximum(kc_ma, 1e-10)
            features[f'kc_position_{window}'] = (close - kc_lower) / np.maximum(kc_upper - kc_lower, 1e-10)
            
            # Keltner %B (similar to Bollinger %B but using ATR-based bands)
            features[f'kc_percent_b_{window}'] = (close - kc_lower) / np.maximum(kc_upper - kc_lower, 1e-10)
            
            # Squeeze detection: Keltner inside Bollinger = volatility squeeze
            bb_ma = _rolling_mean(close, window)
            bb_std = _rolling_std(close, window)
            bb_upper = bb_ma + 2 * bb_std
            bb_lower = bb_ma - 2 * bb_std
            features[f'kc_squeeze_{window}'] = np.where(
                (kc_upper < bb_upper) & (kc_lower > bb_lower), 1, 0
            )

    def _add_microstructure_features(self, df: pd.DataFrame, features: pd.DataFrame):
        """Add microstructure features from order book data."""
        bid = df['bid'].values
        ask = df['ask'].values
        bid_size = df['bid_size'].values
        ask_size = df['ask_size'].values
        
        # Spread
        spread = ask - bid
        mid_price = (bid + ask) / 2
        features['spread'] = spread
        features['spread_bps'] = spread / np.maximum(mid_price, 1e-10) * 10000
        
        # Order book imbalance
        total_size = bid_size + ask_size
        features['order_imbalance'] = (bid_size - ask_size) / np.maximum(total_size, 1e-10)
        
        # Log imbalance
        features['log_imbalance'] = np.log(bid_size / np.maximum(ask_size, 1e-10))
        
        # Weighted spread (size-weighted)
        weighted_bid = np.sum(bid * bid_size) / np.maximum(np.sum(bid_size), 1e-10)
        weighted_ask = np.sum(ask * ask_size) / np.maximum(np.sum(ask_size), 1e-10)
        features['weighted_spread'] = weighted_ask - weighted_bid
        
        # Bid-Ask pressure
        features['bid_pressure'] = bid_size / np.maximum(ask_size, 1e-10)
        
        # Microstructure noise (Roll's spread estimate)
        price_changes = np.diff(mid_price, prepend=mid_price[0])
        cov = pd.Series(price_changes).autocorr(lag=1)
        roll_spread = 2 * np.sqrt(-cov) if cov < 0 else 0
        features['roll_spread'] = roll_spread
    
    def _compute_rsi(self, prices: np.ndarray, window: int = 14) -> np.ndarray:
        """Compute Relative Strength Index."""
        deltas = np.diff(prices, prepend=prices[0])
        gains = np.where(deltas > 0, deltas, 0)
        losses = np.where(deltas < 0, -deltas, 0)
        
        avg_gain = _rolling_mean(gains, window)
        avg_loss = _rolling_mean(losses, window)
        
        rs = avg_gain / np.maximum(avg_loss, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def _ema(self, values: np.ndarray, window: int) -> np.ndarray:
        """Compute Exponential Moving Average."""
        alpha = 2 / (window + 1)
        result = np.zeros_like(values)
        result[0] = values[0]
        for i in range(1, len(values)):
            result[i] = alpha * values[i] + (1 - alpha) * result[i - 1]
        return result
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names this engine produces."""
        # This is a representative list; actual features depend on data availability
        return [
            # Price features
            'return_1', 'return_5', 'return_10', 'return_20',
            'log_return_1',
            'volatility_5', 'volatility_10', 'volatility_20', 'volatility_50',
            'vol_ratio_20', 'vol_ratio_50',
            'price_position_10', 'price_position_20',
            'high_low_ratio', 'close_position', 'acceleration',
            # Volume features
            'dollar_volume', 'volume_change_1', 'volume_change_5',
            'volume_ratio_5', 'volume_ratio_10', 'volume_ratio_20',
            'vpt', 'obv', 'obv_change', 'vwap', 'vwap_distance',
            # Technical features
            'rsi_14', 'rsi_21',
            'macd', 'macd_signal', 'macd_histogram', 'macd_cross',
            'bb_upper_20', 'bb_lower_20', 'bb_width_20', 'bb_position_20',
            'atr_14', 'atr_21', 'atr_percent',
            'stoch_k_14', 'stoch_d_14',
            'mfi_14', 'mfi_21',
            'williams_r_14', 'williams_r_21',
            'cmf_20', 'cmf_50',
            # Ichimoku Cloud features
            'ichimoku_tenkan', 'ichimoku_kijun',
            'ichimoku_senkou_a', 'ichimoku_senkou_b', 'ichimoku_chikou',
            'ichimoku_cloud_thickness', 'ichimoku_cloud_position',
            'ichimoku_tk_cross',
            # Keltner Channel features
            'kc_upper_20', 'kc_lower_20', 'kc_width_20', 'kc_position_20',
            'kc_percent_b_20', 'kc_squeeze_20',
            'kc_upper_50', 'kc_lower_50', 'kc_width_50', 'kc_position_50',
            'kc_percent_b_50', 'kc_squeeze_50',
            # Microstructure features
            'spread', 'spread_bps', 'order_imbalance', 'log_imbalance',
            'bid_pressure', 'roll_spread',
        ]
    
    def get_feature_count(self) -> int:
        """Get total number of features."""
        return len(self.get_feature_names())
