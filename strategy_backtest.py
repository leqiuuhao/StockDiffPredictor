"""
模块 4：策略回测引擎 — 参考 backtesting.py (kernc/backtesting.py) 设计

backtesting.py 核心思想：事件驱动、向量化计算、交互式可视化。
本模块基于导数信号策略进行回测，计算核心绩效指标。

指标：总收益率、夏普比率、最大回撤、胜率、盈亏比、权益曲线
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class TradeRecord:
    entry_date: str
    exit_date: str
    entry_price: float
    exit_price: float
    direction: str     # 'long' / 'short'
    pnl: float
    pnl_pct: float
    holding_days: int


@dataclass
class BacktestReport:
    strategy_name: str
    start_date: str
    end_date: str
    total_days: int
    initial_capital: float
    final_equity: float
    total_return: float         # %
    annual_return: float        # %
    sharpe_ratio: float
    max_drawdown: float         # %
    max_drawdown_days: int
    win_rate: float             # %
    profit_factor: float        # 盈亏比
    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float              # %
    avg_loss: float             # %
    avg_holding_days: float
    equity_curve: pd.DataFrame = None
    trades: list = field(default_factory=list)
    monthly_returns: pd.DataFrame = None


# ═══════════════════════════════════════════════════════════════
# 回测核心
# ═══════════════════════════════════════════════════════════════

def run_backtest(df: pd.DataFrame, df_result: pd.DataFrame,
                 initial_capital: float = 100000.0,
                 commission: float = 0.0003,
                 strategy_name: str = "导数信号策略") -> BacktestReport:
    """基于导数信号的简单回测"""

    n = len(df_result)
    if n < 60:
        return None

    # 对齐数据
    closes = df['close'].values[-n:]
    dates = df_result['date'].values
    d1_vals = df_result['d1'].values
    d2_vals = df_result['d2'].values
    d3_vals = df_result['d3'].values

    # 生成每日信号：-1=卖出, 0=持有/空仓, 1=买入
    signals = np.zeros(n, dtype=int)
    for i in range(1, n):
        d1, d2, d3 = d1_vals[i], d2_vals[i], d3_vals[i]
        eps = 0.01

        d1_s = 1 if d1 > eps else (-1 if d1 < -eps else 0)
        d2_s = 1 if d2 > eps else (-1 if d2 < -eps else 0)
        d3_s = 1 if d3 > eps else (-1 if d3 < -eps else 0)

        # 买入信号
        if d1_s == 1 and d2_s == 1 and d3_s >= 0:
            signals[i] = 1
        elif d1_s == -1 and d2_s == 1 and d3_s == 1:
            signals[i] = 1
        elif d1_s == 0 and d2_s == 1:
            signals[i] = 1
        # 卖出信号
        elif d1_s == -1 and d2_s == -1 and d3_s <= 0:
            signals[i] = -1
        elif d1_s == 1 and d2_s == -1 and d3_s == -1:
            signals[i] = -1
        elif d1_s == 0 and d2_s == -1:
            signals[i] = -1

    # 模拟交易
    capital = initial_capital
    position = 0        # 持仓数量
    equity = np.zeros(n)
    in_position = False
    entry_price = 0
    entry_idx = 0
    trades = []

    for i in range(n):
        price = closes[i]

        if not in_position and signals[i] == 1:
            # 开多仓
            position = capital * 0.95 / price  # 95%仓位
            capital -= position * price * (1 + commission)
            entry_price = price
            entry_idx = i
            in_position = True
        elif in_position and signals[i] == -1:
            # 平仓
            capital += position * price * (1 - commission)
            pnl = (price - entry_price) * position
            pnl_pct = (price / entry_price - 1) * 100
            holding_days = i - entry_idx

            trades.append(TradeRecord(
                entry_date=str(dates[entry_idx]),
                exit_date=str(dates[i]),
                entry_price=round(entry_price, 2),
                exit_price=round(price, 2),
                direction='long',
                pnl=round(pnl, 2),
                pnl_pct=round(pnl_pct, 2),
                holding_days=holding_days,
            ))
            position = 0
            in_position = False

        equity[i] = capital + (position * price if in_position else 0)

    # 最后强制平仓
    if in_position:
        capital += position * closes[-1] * (1 - commission)
        pnl = (closes[-1] - entry_price) * position
        pnl_pct = (closes[-1] / entry_price - 1) * 100
        trades.append(TradeRecord(
            entry_date=str(dates[entry_idx]),
            exit_date=str(dates[-1]),
            entry_price=round(entry_price, 2),
            exit_price=round(closes[-1], 2),
            direction='long',
            pnl=round(pnl, 2),
            pnl_pct=round(pnl_pct, 2),
            holding_days=n - 1 - entry_idx,
        ))
        equity[-1] = capital

    # 绩效计算
    final_equity = equity[-1]
    total_return = (final_equity / initial_capital - 1) * 100

    # 年化收益率
    trading_days = n
    years = trading_days / 252
    annual_return = ((final_equity / initial_capital) ** (1 / max(years, 0.01)) - 1) * 100

    # 日收益率
    daily_returns = np.diff(equity) / (equity[:-1] + 1e-10)
    daily_returns = np.append([0], daily_returns)

    # 夏普比率
    risk_free = 0.03  # 无风险利率 3%
    excess = daily_returns - risk_free / 252
    sharpe = np.sqrt(252) * np.mean(excess) / (np.std(excess) + 1e-10)

    # 最大回撤
    peak = np.maximum.accumulate(equity)
    drawdown = (equity - peak) / peak * 100
    max_dd = np.min(drawdown)
    max_dd_idx = np.argmin(drawdown)
    # 回撤持续天数
    dd_start = max_dd_idx
    while dd_start > 0 and equity[dd_start] <= peak[dd_start]:
        dd_start -= 1
    max_dd_days = max_dd_idx - dd_start

    # 交易统计
    total_trades = len(trades)
    if total_trades > 0:
        winning = [t for t in trades if t.pnl > 0]
        losing = [t for t in trades if t.pnl <= 0]
        win_rate = len(winning) / total_trades * 100
        avg_win = np.mean([t.pnl_pct for t in winning]) if winning else 0
        avg_loss = np.mean([t.pnl_pct for t in losing]) if losing else 0
        avg_hold = np.mean([t.holding_days for t in trades])

        total_profit = sum(t.pnl for t in winning)
        total_loss = abs(sum(t.pnl for t in losing))
        profit_factor = total_profit / (total_loss + 1e-10)
    else:
        win_rate = 0
        avg_win = 0
        avg_loss = 0
        avg_hold = 0
        profit_factor = 0

    # 权益曲线
    equity_df = pd.DataFrame({
        'date': pd.to_datetime(dates),
        'equity': equity,
        'drawdown': drawdown,
        'return': daily_returns * 100,
    })

    # 月度收益
    equity_df.set_index('date', inplace=True)
    monthly = equity_df['equity'].resample('ME').last().pct_change() * 100
    monthly_returns = monthly.dropna().reset_index()
    monthly_returns.columns = ['month', 'return']

    return BacktestReport(
        strategy_name=strategy_name,
        start_date=str(dates[0]),
        end_date=str(dates[-1]),
        total_days=n,
        initial_capital=initial_capital,
        final_equity=round(final_equity, 2),
        total_return=round(total_return, 2),
        annual_return=round(annual_return, 2),
        sharpe_ratio=round(sharpe, 2),
        max_drawdown=round(max_dd, 2),
        max_drawdown_days=max_dd_days,
        win_rate=round(win_rate, 1),
        profit_factor=round(profit_factor, 2),
        total_trades=total_trades,
        winning_trades=len(winning) if total_trades > 0 else 0,
        losing_trades=len(losing) if total_trades > 0 else 0,
        avg_win=round(avg_win, 2),
        avg_loss=round(avg_loss, 2),
        avg_holding_days=round(avg_hold, 1),
        equity_curve=equity_df,
        trades=trades,
        monthly_returns=monthly_returns,
    )
