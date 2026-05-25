"""
模块 5：形态识别 — 参考 PatternPy / Abu 量化 设计

PatternPy 核心思想：基于 numpy 滑窗比对，高速检测经典图表形态。
本模块实现常见的顶部/底部反转形态和持续形态识别。

形态列表：
  - 头肩顶 / 头肩底
  - 双顶（M头）/ 双底（W底）
  - 三角形整理（上升/下降/对称）
  - 支撑位 / 阻力位
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PatternResult:
    name: str
    type: str           # 'bullish' / 'bearish' / 'neutral'
    found: bool
    confidence: int     # 0-100
    location: str       # 形态出现的位置描述
    description: str
    details: list = field(default_factory=list)


@dataclass
class PatternReport:
    patterns: list = field(default_factory=list)
    support_levels: list = field(default_factory=list)
    resistance_levels: list = field(default_factory=list)
    summary: str = ""


# ═══════════════════════════════════════════════════════════════
# 局部极值点提取
# ═══════════════════════════════════════════════════════════════

def find_peaks_valleys(series: np.ndarray, window: int = 5) -> tuple[list, list]:
    """找局部波峰和波谷"""
    peaks = []
    valleys = []
    n = len(series)

    for i in range(window, n - window):
        left = series[i - window:i]
        right = series[i + 1:i + window + 1]

        if series[i] > np.max(left) and series[i] >= np.max(right):
            peaks.append(i)
        elif series[i] < np.min(left) and series[i] <= np.min(right):
            valleys.append(i)

    return peaks, valleys


# ═══════════════════════════════════════════════════════════════
# 头肩形态识别
# ═══════════════════════════════════════════════════════════════

def detect_head_shoulders(df: pd.DataFrame, window: int = 5) -> PatternResult:
    """头肩顶 / 头肩底"""
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    n = len(closes)

    peaks, valleys = find_peaks_valleys(closes, window)

    # 取最近的峰值
    recent_peaks = [p for p in peaks if p > n - 60]
    recent_valleys = [v for v in valleys if v > n - 60]

    details = []
    found = False
    pattern_type = "neutral"

    # 头肩顶：三个峰值，中间最高
    if len(recent_peaks) >= 3:
        p1, p2, p3 = recent_peaks[-3], recent_peaks[-2], recent_peaks[-1]
        if closes[p2] > closes[p1] and closes[p2] > closes[p3]:
            left_shoulder_high = closes[p1]
            head_high = closes[p2]
            right_shoulder_high = closes[p3]

            # 头部明显高于两肩
            if head_high > left_shoulder_high * 1.03 and head_high > right_shoulder_high * 1.03:
                found = True
                pattern_type = "bearish"
                neckline = min(lows[p1:p3]) if p3 > p1 else closes[p3]
                details.append(f"左肩高点 {closes[p1]:.2f}（索引 {p1}）")
                details.append(f"头部高点 {closes[p2]:.2f}（索引 {p2}）")
                details.append(f"右肩高点 {closes[p3]:.2f}（索引 {p3}）")
                details.append(f"颈线约 {neckline:.2f}")
                details.append("头肩顶是强烈看跌信号，跌破颈线确认反转")

    # 头肩底：三个谷底，中间最低
    if not found and len(recent_valleys) >= 3:
        v1, v2, v3 = recent_valleys[-3], recent_valleys[-2], recent_valleys[-1]
        if closes[v2] < closes[v1] and closes[v2] < closes[v3]:
            left_shoulder_low = closes[v1]
            head_low = closes[v2]
            right_shoulder_low = closes[v3]

            if head_low < left_shoulder_low * 0.97 and head_low < right_shoulder_low * 0.97:
                found = True
                pattern_type = "bullish"
                neckline = max(highs[v1:v3]) if v3 > v1 else closes[v3]
                details.append(f"左肩低点 {closes[v1]:.2f}（索引 {v1}）")
                details.append(f"头部低点 {closes[v2]:.2f}（索引 {v2}）")
                details.append(f"右肩低点 {closes[v3]:.2f}（索引 {v3}）")
                details.append(f"颈线约 {neckline:.2f}")
                details.append("头肩底是强烈看涨信号，突破颈线确认反转")

    confidence = 70 if found else 0

    if found and pattern_type == "bearish":
        desc = "检测到头肩顶形态，属于顶部反转信号，预示价格可能由涨转跌"
    elif found and pattern_type == "bullish":
        desc = "检测到头肩底形态，属于底部反转信号，预示价格可能由跌转涨"
    else:
        desc = "未检测到明显的头肩形态"

    return PatternResult(
        name="头肩形态",
        type=pattern_type,
        found=found,
        confidence=confidence,
        location=f"最近60个交易日" if found else "",
        description=desc,
        details=details,
    )


# ═══════════════════════════════════════════════════════════════
# 双顶 / 双底识别
# ═══════════════════════════════════════════════════════════════

def detect_double_top_bottom(df: pd.DataFrame, window: int = 5) -> list[PatternResult]:
    """双顶(M头) / 双底(W底)"""
    closes = df['close'].values
    peaks, valleys = find_peaks_valleys(closes, window)

    results = []
    recent_peaks = [p for p in peaks if p > len(closes) - 80]
    recent_valleys = [v for v in valleys if v > len(closes) - 80]

    # 双顶
    if len(recent_peaks) >= 2:
        for i in range(len(recent_peaks) - 1):
            p1, p2 = recent_peaks[i], recent_peaks[i + 1]
            if p2 - p1 >= 10:  # 至少间隔10天
                diff_pct = abs(closes[p2] / closes[p1] - 1) * 100
                if diff_pct < 3:  # 两个顶高度接近（<3%）
                    # 中间要有谷底
                    mid_valleys = [v for v in valleys if p1 < v < p2]
                    if mid_valleys:
                        mid_v = mid_valleys[0]
                        decline = (closes[p1] - closes[mid_v]) / closes[p1] * 100
                        if decline > 5:
                            results.append(PatternResult(
                                name="双顶（M头）",
                                type="bearish",
                                found=True,
                                confidence=min(85, 50 + int(decline * 5)),
                                location=f"顶点在 {p1}-{p2} 之间",
                                description=f"检测到双顶形态，两个高点接近（差{diff_pct:.1f}%），中间回落{decline:.1f}%，典型的顶部反转信号",
                                details=[
                                    f"左顶: {closes[p1]:.2f}（{p1}日）",
                                    f"右顶: {closes[p2]:.2f}（{p2}日）",
                                    f"中间低点: {closes[mid_v]:.2f}",
                                    f"回落幅度: {decline:.1f}%",
                                    f"双顶间距: {p2 - p1} 个交易日",
                                    "M头形成后跌破颈线是确认信号",
                                ]
                            ))
                            break

    # 双底
    if len(recent_valleys) >= 2:
        for i in range(len(recent_valleys) - 1):
            v1, v2 = recent_valleys[i], recent_valleys[i + 1]
            if v2 - v1 >= 10:
                diff_pct = abs(closes[v2] / closes[v1] - 1) * 100
                if diff_pct < 3:
                    mid_peaks = [p for p in peaks if v1 < p < v2]
                    if mid_peaks:
                        mid_p = mid_peaks[0]
                        rebound = (closes[mid_p] - closes[v1]) / closes[v1] * 100
                        if rebound > 5:
                            results.append(PatternResult(
                                name="双底（W底）",
                                type="bullish",
                                found=True,
                                confidence=min(85, 50 + int(rebound * 5)),
                                location=f"低点在 {v1}-{v2} 之间",
                                description=f"检测到双底形态，两个低点接近（差{diff_pct:.1f}%），中间反弹{rebound:.1f}%，典型的底部反转信号",
                                details=[
                                    f"左底: {closes[v1]:.2f}（{v1}日）",
                                    f"右底: {closes[v2]:.2f}（{v2}日）",
                                    f"中间高点: {closes[mid_p]:.2f}",
                                    f"反弹幅度: {rebound:.1f}%",
                                    f"双底间距: {v2 - v1} 个交易日",
                                    "W底形成后突破颈线是确认信号",
                                ]
                            ))
                            break

    if not results:
        results.append(PatternResult(
            name="双顶/双底",
            type="neutral",
            found=False,
            confidence=0,
            location="",
            description="未检测到明显的双顶或双底形态",
        ))

    return results


# ═══════════════════════════════════════════════════════════════
# 三角形整理识别
# ═══════════════════════════════════════════════════════════════

def detect_triangle(df: pd.DataFrame, lookback: int = 40) -> PatternResult:
    """三角形整理形态"""
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    n = len(closes)

    if n < lookback:
        return PatternResult(
            name="三角形整理", type="neutral", found=False, confidence=0,
            location="", description="数据不足，无法判断三角形形态"
        )

    recent_highs = highs[-lookback:]
    recent_lows = lows[-lookback:]
    x = np.arange(lookback)

    # 线性拟合高点和低点
    high_slope, high_intercept = np.polyfit(x, recent_highs, 1)
    low_slope, low_intercept = np.polyfit(x, recent_lows, 1)

    details = []
    found = False
    pattern_type = "neutral"
    confidence = 0

    # 高线下降 + 低线上升 = 对称三角形（收敛）
    if high_slope < -0.02 and low_slope > 0.02:
        found = True
        pattern_type = "neutral"
        confidence = 60
        details.append(f"高线斜率 {high_slope:.4f}（下降），低线斜率 {low_slope:.4f}（上升）")
        details.append("价格波动区间收窄，形成对称三角形")
        details.append("突破方向决定后续走势，向上突破看涨，向下突破看跌")
        desc = "对称三角形整理，价格波动收窄，即将选择方向"

    # 高线平/微降 + 低线上升 = 上升三角形（看涨）
    elif abs(high_slope) < 0.02 and low_slope > 0.02:
        found = True
        pattern_type = "bullish"
        confidence = 65
        details.append(f"高线接近水平（斜率 {high_slope:.4f}），低线上升（斜率 {low_slope:.4f}）")
        details.append("低点不断抬高，阻力位水平，上升三角形看涨")
        desc = "上升三角形整理，低点抬高，看涨突破概率较大"

    # 高线下降 + 低线平/微升 = 下降三角形（看跌）
    elif high_slope < -0.02 and abs(low_slope) < 0.02:
        found = True
        pattern_type = "bearish"
        confidence = 65
        details.append(f"高线下降（斜率 {high_slope:.4f}），低线接近水平（斜率 {low_slope:.4f}）")
        details.append("高点不断降低，支撑位水平，下降三角形看跌")
        desc = "下降三角形整理，高点降低，看跌突破概率较大"

    else:
        desc = "未检测到明显的三角形整理形态"

    return PatternResult(
        name="三角形整理",
        type=pattern_type,
        found=found,
        confidence=confidence,
        location=f"最近 {lookback} 个交易日" if found else "",
        description=desc,
        details=details,
    )


# ═══════════════════════════════════════════════════════════════
# 支撑 / 阻力位
# ═══════════════════════════════════════════════════════════════

def find_support_resistance(df: pd.DataFrame, window: int = 5) -> dict:
    """找关键支撑和阻力位"""
    closes = df['close'].values
    highs = df['high'].values
    lows = df['low'].values
    n = len(closes)

    peaks, valleys = find_peaks_valleys(closes, window)

    # 阻力位（近期波峰聚集区）
    recent_peaks = [closes[p] for p in peaks if p > n - 60]
    resistance_levels = []
    if recent_peaks:
        # 聚类
        sorted_peaks = sorted(recent_peaks)
        clusters = []
        current_cluster = [sorted_peaks[0]]
        for p in sorted_peaks[1:]:
            if p / current_cluster[-1] - 1 < 0.03:
                current_cluster.append(p)
            else:
                clusters.append(np.mean(current_cluster))
                current_cluster = [p]
        clusters.append(np.mean(current_cluster))
        resistance_levels = sorted(set(round(c, 2) for c in clusters), reverse=True)[:3]

    # 支撑位（近期波谷聚集区）
    recent_valleys = [closes[v] for v in valleys if v > n - 60]
    support_levels = []
    if recent_valleys:
        sorted_valleys = sorted(recent_valleys)
        clusters = []
        current_cluster = [sorted_valleys[0]]
        for v in sorted_valleys[1:]:
            if v / current_cluster[-1] - 1 < 0.03:
                current_cluster.append(v)
            else:
                clusters.append(np.mean(current_cluster))
                current_cluster = [v]
        clusters.append(np.mean(current_cluster))
        support_levels = sorted(set(round(c, 2) for c in clusters))[:3]

    return {
        'resistance': resistance_levels,
        'support': support_levels,
    }


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def run_pattern_recognition(df: pd.DataFrame) -> PatternReport:
    """运行全部形态识别"""
    patterns = []

    # 头肩形态
    hs = detect_head_shoulders(df)
    patterns.append(hs)

    # 双顶双底
    dtb = detect_double_top_bottom(df)
    patterns.extend(dtb)

    # 三角形
    tri = detect_triangle(df)
    patterns.append(tri)

    # 支撑阻力
    sr = find_support_resistance(df)

    # 生成摘要
    bullish = [p for p in patterns if p.type == 'bullish' and p.found]
    bearish = [p for p in patterns if p.type == 'bearish' and p.found]

    if bullish and bearish:
        summary = f"发现 {len(bullish)} 个看涨形态和 {len(bearish)} 个看跌形态，信号分歧"
    elif bullish:
        summary = f"发现 {len(bullish)} 个看涨形态（{', '.join(p.name for p in bullish)}），技术面偏多"
    elif bearish:
        summary = f"发现 {len(bearish)} 个看跌形态（{', '.join(p.name for p in bearish)}），技术面偏空"
    else:
        summary = "未发现明确的经典图表形态"

    return PatternReport(
        patterns=patterns,
        support_levels=sr['support'],
        resistance_levels=sr['resistance'],
        summary=summary,
    )
