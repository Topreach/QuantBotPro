# Risk Management Manual

## Overview

The Quant System implements a multi-layered risk management framework designed to protect capital while allowing for adaptive trading. Risk controls are enforced at every layer of the system, from position sizing to emergency shutdown.

## Risk Architecture

```
┌─────────────────────────────────────────────┐
│  L7: Monitoring Alerts                      │
│  (Real-time breach notifications)           │
├─────────────────────────────────────────────┤
│  L6: Reconciliation                         │
│  (Trade/position verification)              │
├─────────────────────────────────────────────┤
│  L5: Kill Switch                            │
│  (Emergency stop, cannot be overridden)     │
├─────────────────────────────────────────────┤
│  L3: Risk Governor                          │
│  (Hard limits, independent of strategy)     │
├─────────────────────────────────────────────┤
│  L3: Allocator                              │
│  (Uncertainty-aware position sizing)        │
├─────────────────────────────────────────────┤
│  L2: Crowding Detector                      │
│  (Market crowding assessment)               │
└─────────────────────────────────────────────┘
```

## Hard Limits (Risk Governor)

The Risk Governor enforces hard limits that **cannot be overridden** by any strategy or operator:

| Limit | Default | Description |
|-------|---------|-------------|
| Max Drawdown | 15% | Peak-to-trough decline |
| Max Daily Loss | 5% | Single-day P&L loss |
| Max Weekly Loss | 10% | Rolling 7-day P&L loss |
| Max Exposure | 100% | Total notional exposure / equity |
| Max Concentration | 50% | Single asset / total exposure |

### Breach Levels

- **Warning** (>80% of limit): Alert generated, position sizing reduced
- **High** (>100% of limit): Trading halted for that symbol
- **Critical** (>150% of limit): Full trading halt, kill switch triggered

## Position Sizing (Allocator)

Position sizing follows an uncertainty-aware Kelly criterion:

```
Position Size = Base Kelly × Confidence × Regime Penalty × Crowding Penalty
```

### Adjustment Factors

1. **Confidence**: Strategy signal confidence (0.0 - 1.0)
   - Below `min_confidence` (default 0.3): No position
2. **Regime Uncertainty**: Bayesian GMM uncertainty score
   - High uncertainty → reduced position (up to 50% penalty)
3. **Crowding Score**: Market crowding assessment
   - High crowding → reduced position (up to 30% penalty)
4. **Max Position Size**: Hard cap at 25% of portfolio equity

## Crowding Detection

The Crowding Detector monitors four metrics to identify crowded trades:

| Metric | Threshold | Description |
|--------|-----------|-------------|
| OI Change | >30% | Open interest spike |
| Funding Rate | >0.1% | Extreme funding costs |
| Volume Concentration | >40% | Uneven volume distribution |
| Long/Short Ratio | >3.0 | Extreme positioning |

A crowding score >0.5 triggers position reduction.

## Kill Switch

The Kill Switch provides emergency stop functionality:

### Trigger Types
- **MANUAL**: Operator-initiated stop
- **MAX_DRAWDOWN**: Automatic on 15%+ drawdown
- **DAILY_LOSS**: Automatic on 5%+ daily loss
- **WEEKLY_LOSS**: Automatic on 10%+ weekly loss
- **META_DRIFT**: EDM accuracy degradation detected
- **RECONCILIATION**: Trade/position mismatch detected
- **EXCHANGE_ERROR**: Exchange API failures
- **DATA_QUALITY**: Data pipeline corruption detected

### States
1. **ARMED**: Normal operation
2. **TRIGGERED**: Stop initiated, positions being unwound
3. **UNWINDING**: Positions being closed
4. **HALTED**: All positions closed, trading stopped
5. **RECOVERING**: System recovering
6. **ARMED**: Ready for trading (requires human authorization)

### Recovery
- Kill switch requires **human authorization** to restart
- All positions must be reconciled before restart
- A restart event is logged in the audit chain

## Meta-Drift Monitoring

The Meta-Drift Monitor tracks the performance of the EDM system itself:

- **Accuracy Tracking**: Records prediction accuracy over time
- **Z-Score Monitoring**: Statistical significance of accuracy changes
- **Fallback Trigger**: If accuracy drops below 40% or Z-score < -2.0
- **Alert Cooldown**: Maximum 1 alert per hour per source

When meta-drift is detected:
1. Alert sent to all configured channels
2. Strategy selection falls back to simpler methods
3. Position sizes are reduced by 50%
4. EDM model is flagged for retraining

## Reconciliation

The Reconciliation Engine verifies system state against exchange state:

### Checks
- **Trade Reconciliation**: Every trade matched against exchange records
- **Position Reconciliation**: Open positions verified against exchange
- **Balance Reconciliation**: Wallet balances verified
- **Fee Reconciliation**: Trading fees audited

### Threshold
- Default tolerance: 0.01% discrepancy
- 3 consecutive failures → Kill Switch trigger

## Audit Trail

All risk events are recorded in the cryptographic audit chain:

- Every risk check result
- Every limit breach (warning, high, critical)
- Every kill switch trigger and recovery
- Every reconciliation result
- Every configuration change

The audit chain uses SHA-256 hashing with each entry containing the hash of the previous entry, making tampering detectable.

## Emergency Procedures

### 1. System Halt (Automatic)
- Risk Governor detects critical breach
- Kill Switch triggers automatically
- All open orders cancelled
- All positions closed at market
- System enters HALTED state
- Alert sent to all channels

### 2. Manual Intervention
```python
# Via API
POST /api/v1/kill-switch/trigger
{
    "reason": "Manual override - market instability",
    "authorized_by": "operator_name"
}

# Via code
kill_switch.trigger(
    reason="Manual override",
    trigger_type=KillSwitchTrigger.MANUAL,
)
```

### 3. Recovery
1. Investigate root cause
2. Verify all positions are closed
3. Check reconciliation reports
4. Authorize restart
5. Monitor closely for first hour

## Risk Limits Configuration

```yaml
# config/production.yaml
portfolio:
  max_drawdown_pct: 0.15        # 15% max drawdown
  max_daily_loss_pct: 0.05      # 5% daily loss limit
  max_weekly_loss_pct: 0.10     # 10% weekly loss limit
  max_exposure_pct: 1.0         # 100% max exposure
  max_concentration_pct: 0.50   # 50% max concentration
  max_position_size_pct: 0.25   # 25% max single position
  min_confidence: 0.3           # Minimum signal confidence
```

## Monitoring

### Key Risk Metrics
- Current drawdown (%)
- Daily P&L (%)
- Weekly P&L (%)
- Total exposure (%)
- Largest position concentration (%)
- Crowding scores by symbol
- Number of risk breaches
- Kill switch state

### Alert Severity Levels
- **DEBUG**: Informational only
- **INFO**: Normal operations
- **WARNING**: Approaching limits (>80%)
- **HIGH**: Limit breached, action taken
- **CRITICAL**: System halted, immediate attention required
