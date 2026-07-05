"""
Slippage Model (L4)
===================
Market impact and slippage estimation for order execution.
Provides cost estimates for trade execution to inform order
sizing and execution algorithm selection.

Operational Reality Check:
- ✅ Square-root market impact model (Almgren-Chriss inspired)
- ✅ Linear slippage model as alternative
- ✅ Bid-ask spread cost estimation
- ✅ Volume-based impact projection
- ✅ Time-based urgency cost tradeoff
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SlippageModel:
    """
    Market impact and slippage estimation.

    Supports multiple impact models:
    - square_root: Almgren-Chriss inspired sqrt(volume) impact
    - linear: Linear impact proportional to participation rate
    - custom: User-defined impact function

    The model estimates:
    1. Permanent market impact (information leakage)
    2. Temporary market impact (liquidity demand)
    3. Bid-ask spread cost
    4. Total expected slippage in basis points
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}

        # Model configuration
        execution_config = self.config.get("execution", {})
        slippage_config = execution_config.get("slippage", {})

        self.model_type = slippage_config.get("model", "square_root")
        self.base_cost_bps = slippage_config.get("cost_bps", 5.0)
        self.impact_constant = slippage_config.get("impact_constant", 0.1)

        # Exchange-specific fees
        exchange_configs = execution_config.get("exchanges", {})
        self._exchange_fees: Dict[str, Dict[str, float]] = {}
        for ex_id, ex_cfg in exchange_configs.items():
            self._exchange_fees[ex_id] = {
                "taker": ex_cfg.get("taker_fee", 0.001),
                "maker": ex_cfg.get("maker_fee", 0.001),
            }

        # Cache for recent estimates
        self._estimate_cache: Dict[str, Dict[str, Any]] = {}

    def estimate_slippage(
        self,
        symbol: str,
        side: str,
        order_value: float,
        volume: float,
        avg_daily_volume: float,
        spread_bps: float,
        volatility: float = 0.0,
        exchange: str = "binance",
        urgency: str = "normal",
    ) -> Dict[str, Any]:
        """
        Estimate total slippage for a potential order.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            order_value: Total order value in quote currency
            volume: Order volume in base currency
            avg_daily_volume: Average daily volume in base currency
            spread_bps: Current bid-ask spread in basis points
            volatility: Current volatility (optional, for impact scaling)
            exchange: Exchange identifier
            urgency: "low", "normal", "high" - affects execution speed

        Returns:
            Dict with slippage estimates in bps and quote currency
        """
        # Participation rate
        participation_rate = volume / max(avg_daily_volume, 1e-8)

        # 1. Spread cost (half-spread for market orders)
        spread_cost_bps = spread_bps / 2.0

        # 2. Market impact based on model type
        if self.model_type == "square_root":
            impact_bps = self._square_root_impact(
                order_value, avg_daily_volume * self._get_avg_price(symbol, volume),
                volatility
            )
        elif self.model_type == "linear":
            impact_bps = self._linear_impact(participation_rate)
        else:
            impact_bps = self._square_root_impact(
                order_value, avg_daily_volume * self._get_avg_price(symbol, volume),
                volatility
            )

        # 3. Exchange fee
        fee_bps = self._get_fee_bps(exchange, side)

        # 4. Urgency adjustment
        urgency_multiplier = self._get_urgency_multiplier(urgency)

        # Total slippage
        total_slippage_bps = (
            spread_cost_bps + impact_bps + fee_bps
        ) * urgency_multiplier

        # Estimate in quote currency
        slippage_quote = (total_slippage_bps / 10000.0) * order_value

        result = {
            "symbol": symbol,
            "side": side,
            "order_value": order_value,
            "participation_rate": participation_rate,
            "spread_cost_bps": round(spread_cost_bps, 4),
            "impact_bps": round(impact_bps, 4),
            "fee_bps": round(fee_bps, 4),
            "urgency_multiplier": urgency_multiplier,
            "total_slippage_bps": round(total_slippage_bps, 4),
            "slippage_quote": round(slippage_quote, 6),
            "model": self.model_type,
        }

        # Cache the estimate
        cache_key = f"{symbol}:{side}:{urgency}"
        self._estimate_cache[cache_key] = result

        return result

    def _square_root_impact(
        self,
        order_value: float,
        daily_volume_value: float,
        volatility: float,
    ) -> float:
        """
        Almgren-Chriss square-root impact model.

        Impact = impact_constant * sigma * (Q / V)^0.5

        Where:
        - sigma: daily volatility
        - Q: order size
        - V: daily volume
        """
        if daily_volume_value <= 0 or order_value <= 0:
            return self.base_cost_bps

        participation = order_value / daily_volume_value
        vol_scalar = max(volatility, 0.01)  # minimum 1% vol

        impact = self.impact_constant * vol_scalar * np.sqrt(participation) * 10000  # convert to bps

        return float(min(impact, 100.0))  # cap at 100 bps

    def _linear_impact(self, participation_rate: float) -> float:
        """
        Linear impact model.

        Impact = impact_constant * participation_rate * 10000
        """
        impact = self.impact_constant * participation_rate * 10000
        return float(min(impact, 50.0))  # cap at 50 bps

    def _get_avg_price(self, symbol: str, volume: float) -> float:
        """Get average price estimate for a symbol."""
        # In production, this would come from market data
        # For now, return a reasonable default
        price_map = {
            "BTC/USDT": 50000.0,
            "ETH/USDT": 3000.0,
            "SOL/USDT": 150.0,
            "BNB/USDT": 300.0,
            "AVAX/USDT": 35.0,
        }
        return price_map.get(symbol, 100.0)

    def _get_fee_bps(self, exchange: str, side: str) -> float:
        """Get exchange fee in basis points."""
        fees = self._exchange_fees.get(exchange, {"taker": 0.001, "maker": 0.001})
        # Default to taker fee for slippage estimation (conservative)
        return fees.get("taker", 0.001) * 10000  # convert to bps

    def _get_urgency_multiplier(self, urgency: str) -> float:
        """Get urgency multiplier for slippage."""
        multipliers = {
            "low": 0.7,      # Patient execution, lower impact
            "normal": 1.0,   # Balanced execution
            "high": 1.5,     # Urgent execution, higher impact
        }
        return multipliers.get(urgency, 1.0)

    def estimate_optimal_participation(
        self,
        symbol: str,
        side: str,
        order_value: float,
        avg_daily_volume: float,
        max_slippage_bps: float,
        exchange: str = "binance",
    ) -> Dict[str, Any]:
        """
        Estimate the optimal participation rate given a max slippage constraint.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            order_value: Total order value
            avg_daily_volume: Average daily volume
            max_slippage_bps: Maximum acceptable slippage
            exchange: Exchange identifier

        Returns:
            Dict with optimal participation rate and estimated duration
        """
        # Binary search for optimal participation rate
        lo, hi = 0.001, 0.5  # 0.1% to 50% of daily volume
        best_rate = 0.01

        for _ in range(20):  # 20 iterations for precision
            mid = (lo + hi) / 2.0

            # Estimate slippage at this participation rate
            daily_volume_value = avg_daily_volume * self._get_avg_price(symbol, 0)
            impact = self._square_root_impact(order_value, daily_volume_value * mid, 0.01)
            spread_cost = 2.0  # assume 2 bps spread
            fee = self._get_fee_bps(exchange, side)
            total = (spread_cost + impact + fee)

            if total <= max_slippage_bps:
                best_rate = mid
                lo = mid
            else:
                hi = mid

        # Estimate execution duration
        daily_volume_needed = order_value / (best_rate * self._get_avg_price(symbol, 0))
        estimated_hours = (daily_volume_needed / max(avg_daily_volume, 1e-8)) * 24

        return {
            "symbol": symbol,
            "side": side,
            "optimal_participation_rate": round(best_rate, 4),
            "estimated_slippage_bps": round(
                self.estimate_slippage(
                    symbol, side, order_value,
                    order_value / self._get_avg_price(symbol, 0),
                    avg_daily_volume, 2.0, 0.01, exchange, "normal"
                )["total_slippage_bps"],
                2,
            ),
            "estimated_hours": round(estimated_hours, 2),
            "max_slippage_constraint": max_slippage_bps,
        }

    def estimate_twap_slippage(
        self,
        symbol: str,
        side: str,
        total_value: float,
        avg_daily_volume: float,
        n_slices: int,
        interval_seconds: int,
        exchange: str = "binance",
    ) -> Dict[str, Any]:
        """
        Estimate total slippage for a TWAP execution.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            total_value: Total order value
            avg_daily_volume: Average daily volume
            n_slices: Number of TWAP slices
            interval_seconds: Seconds between slices
            exchange: Exchange identifier

        Returns:
            Dict with per-slice and total slippage estimates
        """
        slice_value = total_value / n_slices
        slice_volume = slice_value / self._get_avg_price(symbol, 0)
        total_duration = n_slices * interval_seconds

        # Per-slice slippage (lower impact due to smaller size)
        per_slice_estimate = self.estimate_slippage(
            symbol, side, slice_value, slice_volume,
            avg_daily_volume, 2.0, 0.01, exchange, "low"
        )

        # Total slippage (not simply n_slices * per_slice due to market impact decay)
        # TWAP reduces impact by spreading over time
        total_slippage_bps = per_slice_estimate["total_slippage_bps"] * np.sqrt(n_slices)
        total_slippage_quote = (total_slippage_bps / 10000.0) * total_value

        return {
            "symbol": symbol,
            "side": side,
            "total_value": total_value,
            "n_slices": n_slices,
            "slice_value": slice_value,
            "interval_seconds": interval_seconds,
            "total_duration_minutes": total_duration / 60.0,
            "per_slice_slippage_bps": per_slice_estimate["total_slippage_bps"],
            "total_slippage_bps": round(float(total_slippage_bps), 4),
            "total_slippage_quote": round(float(total_slippage_quote), 6),
        }

    def estimate_vwap_slippage(
        self,
        symbol: str,
        side: str,
        total_value: float,
        volume_profile: List[float],
        exchange: str = "binance",
    ) -> Dict[str, Any]:
        """
        Estimate slippage for VWAP execution given a volume profile.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            total_value: Total order value
            volume_profile: List of expected volume fractions per period (should sum to 1.0)
            exchange: Exchange identifier

        Returns:
            Dict with per-period and total slippage estimates
        """
        if not volume_profile:
            return {"error": "Volume profile is empty"}

        total_volume = sum(volume_profile)
        if total_volume <= 0:
            return {"error": "Volume profile sums to zero"}

        # Normalize volume profile
        volume_profile = [v / total_volume for v in volume_profile]

        n_periods = len(volume_profile)
        avg_price = self._get_avg_price(symbol, 0)
        avg_daily_volume = sum(volume_profile) * 100000  # rough daily vol estimate

        total_slippage_bps = 0.0
        period_estimates = []

        for i, vol_fraction in enumerate(volume_profile):
            period_value = total_value * vol_fraction
            period_volume = period_value / avg_price

            estimate = self.estimate_slippage(
                symbol, side, period_value, period_volume,
                avg_daily_volume * vol_fraction, 2.0, 0.01, exchange, "normal"
            )

            period_estimates.append({
                "period": i,
                "volume_fraction": vol_fraction,
                "slippage_bps": estimate["total_slippage_bps"],
                "slippage_quote": estimate["slippage_quote"],
            })

            total_slippage_bps += estimate["total_slippage_bps"] * vol_fraction

        total_slippage_quote = (total_slippage_bps / 10000.0) * total_value

        return {
            "symbol": symbol,
            "side": side,
            "total_value": total_value,
            "n_periods": n_periods,
            "total_slippage_bps": round(total_slippage_bps, 4),
            "total_slippage_quote": round(total_slippage_quote, 6),
            "period_estimates": period_estimates,
        }

    def get_execution_cost(
        self,
        symbol: str,
        side: str,
        order_value: float,
        volume: float,
        avg_daily_volume: float,
        spread_bps: float,
        exchange: str = "binance",
    ) -> Dict[str, float]:
        """
        Get breakdown of execution costs.

        Returns:
            Dict with cost components in quote currency
        """
        estimate = self.estimate_slippage(
            symbol, side, order_value, volume,
            avg_daily_volume, spread_bps, exchange=exchange
        )

        total_cost = estimate["slippage_quote"]

        return {
            "spread_cost": total_cost * (estimate["spread_cost_bps"] / estimate["total_slippage_bps"])
            if estimate["total_slippage_bps"] > 0 else 0,
            "impact_cost": total_cost * (estimate["impact_bps"] / estimate["total_slippage_bps"])
            if estimate["total_slippage_bps"] > 0 else 0,
            "fee_cost": total_cost * (estimate["fee_bps"] / estimate["total_slippage_bps"])
            if estimate["total_slippage_bps"] > 0 else 0,
            "total_cost": total_cost,
            "total_cost_bps": estimate["total_slippage_bps"],
        }

    def should_use_limit_order(
        self,
        symbol: str,
        side: str,
        order_value: float,
        spread_bps: float,
        max_wait_seconds: float = 30.0,
    ) -> Tuple[bool, float]:
        """
        Determine if a limit order is preferable to market order.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            order_value: Order value
            spread_bps: Current spread
            max_wait_seconds: Maximum acceptable wait time

        Returns:
            Tuple of (use_limit_order, estimated_savings_bps)
        """
        # If spread is very tight, market order is fine
        if spread_bps < 1.0:
            return False, 0.0

        # If order is very large, limit order to avoid impact
        if order_value > 10000:
            return True, spread_bps / 2.0

        # For moderate orders with moderate spread, limit order saves half-spread
        savings = spread_bps / 2.0
        use_limit = savings > 2.0  # Only use limit if savings > 2 bps

        return use_limit, savings

    def compute_dynamic_position_size(
        self,
        symbol: str,
        side: str,
        capital: float,
        edge: float,
        uncertainty: float,
        avg_daily_volume: float,
        max_risk_per_trade: float = 0.02,
        max_participation: float = 0.1,
        exchange: str = "binance",
    ) -> Dict[str, Any]:
        """
        Compute optimal position size accounting for slippage costs.

        Uses a Kelly-inspired approach that reduces size when slippage
        is high (low liquidity, high volatility) and increases size
        when execution costs are low.

        Args:
            symbol: Trading pair
            side: "buy" or "sell"
            capital: Available capital in quote currency
            edge: Expected edge (excess return) as decimal (e.g., 0.01 = 1%)
            uncertainty: Uncertainty in edge estimate as decimal
            avg_daily_volume: Average daily volume in base currency
            max_risk_per_trade: Maximum fraction of capital to risk (default 2%)
            max_participation: Maximum participation rate of daily volume (default 10%)
            exchange: Exchange identifier

        Returns:
            Dict with position size recommendations
        """
        # 1. Kelly fraction (conservative: half-kelly)
        if uncertainty > 0 and edge > 0:
            kelly_fraction = edge / (uncertainty ** 2 + 1e-10)
            half_kelly = max(0.0, min(kelly_fraction * 0.5, max_risk_per_trade))
        else:
            half_kelly = max_risk_per_trade * 0.5  # Conservative default

        # 2. Base position size from Kelly
        base_position = capital * half_kelly

        # 3. Estimate slippage for this position size
        avg_price = self._get_avg_price(symbol, 0)
        volume = base_position / max(avg_price, 1e-8)
        spread_bps = 2.0  # Default spread estimate

        slippage_estimate = self.estimate_slippage(
            symbol, side, base_position, volume,
            avg_daily_volume, spread_bps, exchange=exchange,
        )
        total_slippage_bps = slippage_estimate["total_slippage_bps"]

        # 4. Slippage penalty: reduce size if slippage eats too much edge
        edge_bps = edge * 10000  # Convert edge to bps
        if edge_bps > 0:
            slippage_ratio = total_slippage_bps / edge_bps
            # If slippage > 50% of edge, reduce size aggressively
            if slippage_ratio > 0.5:
                slippage_penalty = max(0.1, 1.0 - slippage_ratio)
            else:
                slippage_penalty = 1.0
        else:
            slippage_penalty = 0.5  # No edge, halve size

        # 5. Participation rate constraint
        participation_rate = volume / max(avg_daily_volume, 1e-8)
        if participation_rate > max_participation:
            # Scale down to meet participation constraint
            participation_scale = max_participation / max(participation_rate, 1e-10)
        else:
            participation_scale = 1.0

        # 6. Final position size
        adjusted_position = base_position * slippage_penalty * participation_scale
        adjusted_volume = adjusted_position / max(avg_price, 1e-8)

        # 7. Re-estimate slippage at adjusted size
        final_slippage = self.estimate_slippage(
            symbol, side, adjusted_position, adjusted_volume,
            avg_daily_volume, spread_bps, exchange=exchange,
        )

        return {
            "symbol": symbol,
            "side": side,
            "capital": capital,
            "edge_bps": round(edge_bps, 2),
            "kelly_fraction": round(half_kelly, 4),
            "base_position": round(base_position, 2),
            "slippage_penalty": round(slippage_penalty, 4),
            "participation_scale": round(participation_scale, 4),
            "recommended_position": round(adjusted_position, 2),
            "recommended_volume": round(adjusted_volume, 6),
            "estimated_slippage_bps": final_slippage["total_slippage_bps"],
            "estimated_slippage_quote": final_slippage["slippage_quote"],
            "participation_rate": round(participation_rate, 6),
            "max_participation": max_participation,
        }

    def clear_cache(self):
        """Clear the estimate cache."""
        self._estimate_cache.clear()

    def get_cache_size(self) -> int:
        """Get number of cached estimates."""
        return len(self._estimate_cache)
