"""
模块 3：技术指标分析 — 参考 MyTT (mpquant/MyTT) 设计

MyTT 核心思想：用纯 pandas/numpy 实现通达信/同花顺公式，极简百行核心代码。
本模块实现 A 股投资者最常用的技术指标，并给出综合评分信号。

指标列表：MACD、KDJ、RSI、BOLL、WR、BIAS
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class IndicatorResult:
    name: str
    signal: str           # 买入/卖出/中性
    score: int            # -100 ~ +100
    value: float
    details: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


@dataclass
class TechnicalReport:
    indicators: list = field(default_factory=list)
    composite_score: int = 0
    summary: str = ""
    buy_signals: int = 0
    sell_signals: int = 0


# ═══════════════════════════════════════════════════════════════
# 各指标计算与评分
# ═══════════════════════════════════════════════════════════════

def calc_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> IndicatorResult:
    """MACD 指数平滑异同移动平均线"""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    macd_bar = 2 * (dif - dea)

    latest_dif = dif.iloc[-1]
    latest_dea = dea.iloc[-1]
    latest_bar = macd_bar.iloc[-1]
    prev_bar = macd_bar.iloc[-2] if len(macd_bar) >= 2 else 0

    details = []
    score = 0

    # DIF 与 DEA 的关系
    if latest_dif > latest_dea:
        details.append(f"DIF({latest_dif:.4f}) > DEA({latest_dea:.4f})，多方占优")
        score += 20
    else:
        details.append(f"DIF({latest_dif:.4f}) < DEA({latest_dea:.4f})，空方占优")
        score -= 20

    # DIF 在零轴上下
    if latest_dif > 0:
        details.append("DIF 在零轴上方，中期趋势偏多（+15分）")
        score += 15
    else:
        details.append("DIF 在零轴下方，中期趋势偏空（-15分）")
        score -= 15

    # MACD 柱变化
    if latest_bar > 0 and latest_bar > prev_bar:
        details.append("红柱增长，动能增强（+15分）")
        score += 15
    elif latest_bar > 0 and latest_bar < prev_bar:
        details.append("红柱缩短，动能衰减（-10分）")
        score -= 10
    elif latest_bar < 0 and latest_bar < prev_bar:
        details.append("绿柱增长，空方动能增强（-15分）")
        score -= 15
    elif latest_bar < 0 and latest_bar > prev_bar:
        details.append("绿柱缩短，空方动能衰减（+10分）")
        score += 10

    # 金叉死叉
    prev_dif = dif.iloc[-2] if len(dif) >= 2 else 0
    prev_dea = dea.iloc[-2] if len(dea) >= 2 else 0
    if prev_dif <= prev_dea and latest_dif > latest_dea:
        details.append("MACD 金叉（+20分）")
        score += 20
    elif prev_dif >= prev_dea and latest_dif < latest_dea:
        details.append("MACD 死叉（-20分）")
        score -= 20

    score = max(-100, min(100, score))

    if score >= 30:
        signal = "买入"
    elif score <= -30:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="MACD",
        signal=signal,
        score=score,
        value=latest_dif,
        details=details,
        extra={"DIF": round(latest_dif, 4), "DEA": round(latest_dea, 4),
               "BAR": round(latest_bar, 4)}
    )


def calc_kdj(high: pd.Series, low: pd.Series, close: pd.Series,
             n: int = 9, m1: int = 3, m2: int = 3) -> IndicatorResult:
    """KDJ 随机指标"""
    lowest_low = low.rolling(n).min()
    highest_high = high.rolling(n).max()
    rsv = (close - lowest_low) / (highest_high - lowest_low + 1e-10) * 100

    k = rsv.ewm(span=m1, adjust=False).mean()
    d = k.ewm(span=m2, adjust=False).mean()
    j = 3 * k - 2 * d

    latest_k = k.iloc[-1]
    latest_d = d.iloc[-1]
    latest_j = j.iloc[-1]

    details = []
    score = 0

    # KDJ 位置
    if latest_j > 100:
        details.append(f"J 值 {latest_j:.1f} 进入超买区（>100），短期见顶风险（-20分）")
        score -= 20
    elif latest_j < 0:
        details.append(f"J 值 {latest_j:.1f} 进入超卖区（<0），短期见底机会（+20分）")
        score += 20

    if latest_k > 80 and latest_d > 80:
        details.append(f"K({latest_k:.1f}) D({latest_d:.1f}) 均在超买区（-15分）")
        score -= 15
    elif latest_k < 20 and latest_d < 20:
        details.append(f"K({latest_k:.1f}) D({latest_d:.1f}) 均在超卖区（+15分）")
        score += 15

    # KDJ 金叉死叉
    prev_k = k.iloc[-2] if len(k) >= 2 else 0
    prev_d = d.iloc[-2] if len(d) >= 2 else 0
    if prev_k <= prev_d and latest_k > latest_d:
        details.append("KDJ 金叉（+15分）")
        score += 15
    elif prev_k >= prev_d and latest_k < latest_d:
        details.append("KDJ 死叉（-15分）")
        score -= 15

    # 钝化检测
    if latest_j < 20 and latest_k < 20:
        details.append("低位钝化，可能酝酿反弹（+10分）")
        score += 10
    elif latest_j > 80 and latest_k > 80:
        details.append("高位钝化，追高风险大（-10分）")
        score -= 10

    score = max(-100, min(100, score))

    if score >= 25:
        signal = "买入"
    elif score <= -25:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="KDJ",
        signal=signal,
        score=score,
        value=latest_j,
        details=details,
        extra={"K": round(latest_k, 1), "D": round(latest_d, 1), "J": round(latest_j, 1)}
    )


def calc_rsi(close: pd.Series, n: int = 14) -> IndicatorResult:
    """RSI 相对强弱指标"""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1/n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - 100 / (1 + rs)

    latest_rsi = rsi.iloc[-1]
    prev_rsi = rsi.iloc[-2] if len(rsi) >= 2 else 50

    details = []
    score = 0

    if latest_rsi > 80:
        details.append(f"RSI={latest_rsi:.1f} 极度超买（>80），强烈卖出信号（-30分）")
        score -= 30
    elif latest_rsi > 70:
        details.append(f"RSI={latest_rsi:.1f} 超买区域（>70），卖出信号（-15分）")
        score -= 15
    elif latest_rsi < 20:
        details.append(f"RSI={latest_rsi:.1f} 极度超卖（<20），强烈买入信号（+30分）")
        score += 30
    elif latest_rsi < 30:
        details.append(f"RSI={latest_rsi:.1f} 超卖区域（<30），买入信号（+15分）")
        score += 15
    elif latest_rsi > 50:
        details.append(f"RSI={latest_rsi:.1f} 偏强区域（+5分）")
        score += 5
    else:
        details.append(f"RSI={latest_rsi:.1f} 偏弱区域（-5分）")
        score -= 5

    # RSI 背离简化检测
    if latest_rsi < 40 and latest_rsi > prev_rsi:
        details.append("RSI 从低位回升，可能出现反弹（+10分）")
        score += 10
    elif latest_rsi > 60 and latest_rsi < prev_rsi:
        details.append("RSI 从高位回落，可能转弱（-10分）")
        score -= 10

    score = max(-100, min(100, score))

    if score >= 20:
        signal = "买入"
    elif score <= -20:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="RSI",
        signal=signal,
        score=score,
        value=latest_rsi,
        details=details,
        extra={"RSI": round(latest_rsi, 1)}
    )


def calc_boll(close: pd.Series, n: int = 20, k: float = 2.0) -> IndicatorResult:
    """BOLL 布林带"""
    mid = close.rolling(n).mean()
    std = close.rolling(n).std()
    upper = mid + k * std
    lower = mid - k * std

    latest_price = close.iloc[-1]
    latest_mid = mid.iloc[-1]
    latest_upper = upper.iloc[-1]
    latest_lower = lower.iloc[-1]
    bandwidth = (latest_upper - latest_lower) / latest_mid * 100

    details = []
    score = 0

    # 价格在布林带中的位置
    position = (latest_price - latest_lower) / (latest_upper - latest_lower + 1e-10)

    if position > 0.95:
        details.append(f"价格接近上轨 {latest_upper:.2f}，超买信号（-20分）")
        score -= 20
    elif position > 0.7:
        details.append("价格在布林带上半区，偏强（+5分）")
        score += 5
    elif position < 0.05:
        details.append(f"价格接近下轨 {latest_lower:.2f}，超卖信号（+20分）")
        score += 20
    elif position < 0.3:
        details.append("价格在布林带下半区，偏弱（-5分）")
        score -= 5

    # 带宽变化
    prev_bandwidth = (upper.iloc[-2] - lower.iloc[-2]) / mid.iloc[-2] * 100 if len(close) >= 21 else bandwidth
    if bandwidth < prev_bandwidth * 0.85:
        details.append(f"布林带收窄（带宽 {bandwidth:.1f}%），可能变盘（±0分）")
    elif bandwidth > prev_bandwidth * 1.15:
        details.append(f"布林带扩张（带宽 {bandwidth:.1f}%），趋势强化")

    score = max(-100, min(100, score))

    if score >= 15:
        signal = "买入"
    elif score <= -15:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="BOLL",
        signal=signal,
        score=score,
        value=position * 100,
        details=details,
        extra={"upper": round(latest_upper, 2), "mid": round(latest_mid, 2),
               "lower": round(latest_lower, 2), "bandwidth": f"{bandwidth:.1f}%",
               "position": f"{position:.1%}"}
    )


def calc_wr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> IndicatorResult:
    """WR 威廉指标"""
    highest_high = high.rolling(n).max()
    lowest_low = low.rolling(n).min()
    wr = (highest_high - close) / (highest_high - lowest_low + 1e-10) * 100

    latest_wr = wr.iloc[-1]

    details = []
    score = 0

    if latest_wr > 80:
        details.append(f"WR={latest_wr:.1f} > 80，严重超卖（+25分）")
        score += 25
    elif latest_wr > 50:
        details.append(f"WR={latest_wr:.1f} 偏弱（-10分）")
        score -= 10
    elif latest_wr < 20:
        details.append(f"WR={latest_wr:.1f} < 20，严重超买（-25分）")
        score -= 25
    elif latest_wr < 50:
        details.append(f"WR={latest_wr:.1f} 偏强（+10分）")
        score += 10

    score = max(-100, min(100, score))

    if score >= 20:
        signal = "买入"
    elif score <= -20:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="WR",
        signal=signal,
        score=score,
        value=latest_wr,
        details=details,
        extra={"WR": round(latest_wr, 1)}
    )


def calc_bias(close: pd.Series, n: int = 6) -> IndicatorResult:
    """BIAS 乖离率"""
    ma = close.rolling(n).mean()
    bias = (close - ma) / ma * 100

    latest_bias = bias.iloc[-1]

    details = []
    score = 0

    if latest_bias > 10:
        details.append(f"BIAS={latest_bias:.2f}% > 10%，严重正乖离，回调风险大（-25分）")
        score -= 25
    elif latest_bias > 5:
        details.append(f"BIAS={latest_bias:.2f}% > 5%，正乖离偏大（-10分）")
        score -= 10
    elif latest_bias < -10:
        details.append(f"BIAS={latest_bias:.2f}% < -10%，严重负乖离，反弹机会大（+25分）")
        score += 25
    elif latest_bias < -5:
        details.append(f"BIAS={latest_bias:.2f}% < -5%，负乖离偏大（+10分）")
        score += 10
    else:
        details.append(f"BIAS={latest_bias:.2f}%，乖离正常")

    score = max(-100, min(100, score))

    if score >= 15:
        signal = "买入"
    elif score <= -15:
        signal = "卖出"
    else:
        signal = "中性"

    return IndicatorResult(
        name="BIAS",
        signal=signal,
        score=score,
        value=latest_bias,
        details=details,
        extra={"BIAS%": round(latest_bias, 2)}
    )


# ═══════════════════════════════════════════════════════════════
# 综合评分
# ═══════════════════════════════════════════════════════════════

def run_technical_analysis(df: pd.DataFrame) -> TechnicalReport:
    """运行完整技术指标分析，加权综合评分"""

    close = df['close']
    high = df['high']
    low = df['low']

    results = [
        calc_macd(close),
        calc_kdj(high, low, close),
        calc_rsi(close),
        calc_boll(close),
        calc_wr(high, low, close),
        calc_bias(close),
    ]

    # 加权综合：趋势类权重大于震荡类
    weights = {'MACD': 0.25, 'KDJ': 0.20, 'RSI': 0.20,
               'BOLL': 0.15, 'WR': 0.10, 'BIAS': 0.10}

    composite = sum(r.score * weights.get(r.name, 0.15) for r in results)
    composite = max(-100, min(100, round(composite)))

    buy_count = sum(1 for r in results if r.signal == '买入')
    sell_count = sum(1 for r in results if r.signal == '卖出')

    if composite >= 30:
        summary = f"技术面偏多（{buy_count} 买入 / {sell_count} 卖出），建议关注做多机会"
    elif composite <= -30:
        summary = f"技术面偏空（{buy_count} 买入 / {sell_count} 卖出），建议回避或减仓"
    else:
        summary = f"技术面中性（{buy_count} 买入 / {sell_count} 卖出），信号不明确，建议观望"

    return TechnicalReport(
        indicators=results,
        composite_score=composite,
        summary=summary,
        buy_signals=buy_count,
        sell_signals=sell_count,
    )
