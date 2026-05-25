"""
多智能体交易分析模块 — 参考 TradingAgents 架构设计

Agent 流水线:
  Analyst Team (Technical/Sentiment/Trend) → Research Team (Bull/Bear Debate)
  → Trader → Risk Manager → Portfolio Manager → 最终报告

纯规则驱动，无需 LLM API，所有分析基于现有 core.py 数据。
"""

import pandas as pd
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from core import (
    get_stock_data, calculate_derivatives, generate_signal,
    get_stock_name, get_stock_quote, smooth_price
)


@dataclass
class AgentReport:
    agent: str
    role: str
    score: int          # -100 ~ +100，正=看多，负=看空
    confidence: int     # 0 ~ 100
    summary: str
    details: list = field(default_factory=list)
    key_metrics: dict = field(default_factory=dict)


@dataclass
class FinalReport:
    code: str
    name: str
    timestamp: str
    recommendation: str       # 强烈买入/买入/持有/卖出/强烈卖出
    confidence: int           # 0-100
    risk_level: str           # 低/中/高
    position_suggestion: str  # 仓位建议
    bull_score: int
    bear_score: int
    agent_reports: list = field(default_factory=list)
    debate_summary: str = ""
    caveats: list = field(default_factory=list)


# ═══════════════════════════════════════════════════════════════
# Analyst Team — 3 个并行的专业分析师
# ═══════════════════════════════════════════════════════════════

class TechnicalAnalyst:
    """技术分析师 — 专注导数信号和形态识别"""

    role = "技术面分析师"
    weight = 0.35

    def analyze(self, df: pd.DataFrame, df_result: pd.DataFrame,
                signal_info: dict) -> AgentReport:
        d1, d2, d3 = signal_info['d1'], signal_info['d2'], signal_info['d3']
        prev_d1 = signal_info.get('prev_d1', 0)
        prev_d2 = signal_info.get('prev_d2', 0)
        prev_d3 = signal_info.get('prev_d3', 0)

        details = []
        score = 0

        # d1 速度分析
        if d1 > 0.02:
            details.append(f"d1={d1:.4f} > 0，价格处于上升趋势（+25分）")
            score += 25
        elif d1 < -0.02:
            details.append(f"d1={d1:.4f} < 0，价格处于下降趋势（-25分）")
            score -= 25
        else:
            details.append(f"d1={d1:.4f} ≈ 0，横盘震荡（0分）")

        # d2 加速度分析
        if d2 > 0.005:
            details.append(f"d2={d2:.4f} > 0，上涨加速中（+20分）")
            score += 20
        elif d2 < -0.005:
            details.append(f"d2={d2:.4f} < 0，上涨减速或下跌加速（-20分）")
            score -= 20
        else:
            details.append(f"d2={d2:.4f} ≈ 0，趋势匀速（0分）")

        # d3 动能分析
        if d3 > 0.002:
            details.append(f"d3={d3:.4f} > 0，动能在积累（+15分）")
            score += 15
        elif d3 < -0.002:
            details.append(f"d3={d3:.4f} < 0，动能在衰竭（-15分）")
            score -= 15
        else:
            details.append(f"d3={d3:.4f} ≈ 0，动能稳定（0分）")

        # 导数方向一致性
        signs = [np.sign(d1), np.sign(d2), np.sign(d3)]
        if signs[0] == signs[1] == signs[2] and signs[0] != 0:
            details.append("d1/d2/d3 方向一致，趋势明确（+10分）")
            score += 10
        elif signs[0] != signs[1] and signs[1] != signs[2]:
            details.append("d1/d2/d3 方向不一致，信号混乱（-10分）")
            score -= 10

        # 导数变化趋势
        if d2 > prev_d2 and d2 > 0:
            details.append("加速度在增大，动能正在积累（+10分）")
            score += 10
        elif d2 < prev_d2 and d2 < 0:
            details.append("加速度在减小，动能正在衰竭（-10分）")
            score -= 10

        # 背离检测
        strength = signal_info.get('strength', '')
        if '顶背离' in strength:
            details.append("检测到顶背离信号（-20分）")
            score -= 20
        if '底背离' in strength:
            details.append("检测到底背离信号（+20分）")
            score += 20

        score = max(-100, min(100, score))
        confidence = min(90, 50 + abs(score) // 2)

        signal = signal_info.get('signal', '观望')
        return AgentReport(
            agent="TechnicalAnalyst",
            role=self.role,
            score=score,
            confidence=confidence,
            summary=f"导数分析：{signal}（d1={d1:.4f}, d2={d2:.4f}, d3={d3:.4f}）",
            details=details,
            key_metrics={'d1': d1, 'd2': d2, 'd3': d3}
        )


class SentimentAnalyst:
    """情绪分析师 — 专注成交量和价格动能"""

    role = "市场情绪分析师"
    weight = 0.30

    def analyze(self, df: pd.DataFrame, df_result: pd.DataFrame,
                signal_info: dict) -> AgentReport:
        details = []
        score = 0

        closes = df['close']
        volumes = df['volume'] if 'volume' in df.columns else pd.Series([0] * len(df))

        # 价格动能：近5日 vs 近20日涨幅
        if len(closes) >= 20:
            ret_5d = (closes.iloc[-1] / closes.iloc[-6] - 1) * 100
            ret_20d = (closes.iloc[-1] / closes.iloc[-21] - 1) * 100

            if ret_5d > 3:
                details.append(f"近5日涨幅 {ret_5d:.2f}%，短期动能强劲（+15分）")
                score += 15
            elif ret_5d < -3:
                details.append(f"近5日跌幅 {ret_5d:.2f}%，短期动能疲弱（-15分）")
                score -= 15
            else:
                details.append(f"近5日涨跌幅 {ret_5d:.2f}%，短期走势平稳")

            if ret_20d > 6:
                details.append(f"近20日涨幅 {ret_20d:.2f}%，中线趋势向好（+10分）")
                score += 10
            elif ret_20d < -6:
                details.append(f"近20日跌幅 {ret_20d:.2f}%，中线趋势偏空（-10分）")
                score -= 10

        # 成交量分析
        if len(volumes) >= 20:
            vol_5d_avg = volumes.tail(5).mean()
            vol_20d_avg = volumes.tail(20).mean()
            if vol_20d_avg > 0:
                vol_ratio = vol_5d_avg / vol_20d_avg
                if vol_ratio > 1.3:
                    details.append(f"近5日均量是20日均量的 {vol_ratio:.1f} 倍，放量明显（+/-取决于方向）")
                    if ret_5d > 0:
                        score += 10
                    else:
                        score -= 10
                elif vol_ratio < 0.7:
                    details.append(f"近5日均量萎缩至20日的 {vol_ratio:.1f} 倍，交投清淡")
                    score -= 5

        # 波动率分析
        if len(closes) >= 20:
            daily_ret = closes.pct_change().tail(20)
            vol = daily_ret.std() * 100
            if vol > 3:
                details.append(f"20日波动率 {vol:.2f}%，高波动（注意风险）")
                score -= 5
            elif vol < 1:
                details.append(f"20日波动率 {vol:.2f}%，低波动（横盘整理）")

        # 近期涨跌比例
        if len(closes) >= 10:
            up_days = sum(1 for i in range(-10, 0) if closes.iloc[i] > closes.iloc[i-1])
            down_days = 10 - up_days
            if up_days >= 7:
                details.append(f"近10日 {up_days} 涨 {down_days} 跌，多头主导（+10分）")
                score += 10
            elif down_days >= 7:
                details.append(f"近10日 {up_days} 涨 {down_days} 跌，空头主导（-10分）")
                score -= 10

        # 价格与20日均线关系
        if len(closes) >= 20:
            ma20 = closes.rolling(20).mean().iloc[-1]
            price_vs_ma = (closes.iloc[-1] / ma20 - 1) * 100
            if price_vs_ma > 5:
                details.append(f"价格高于MA20 {price_vs_ma:.1f}%，偏离较大")
            elif price_vs_ma < -5:
                details.append(f"价格低于MA20 {price_vs_ma:.1f}%，超跌状态（+10分）")
                score += 10

        score = max(-100, min(100, score))
        confidence = min(85, 45 + abs(score) // 2)

        return AgentReport(
            agent="SentimentAnalyst",
            role=self.role,
            score=score,
            confidence=confidence,
            summary=f"情绪分析得分 {score}，{'偏多' if score > 10 else '偏空' if score < -10 else '中性'}",
            details=details,
            key_metrics={'ret_5d': ret_5d if len(closes) >= 20 else 0,
                         'ret_20d': ret_20d if len(closes) >= 20 else 0}
        )


class TrendAnalyst:
    """趋势分析师 — 专注均线和支撑阻力"""

    role = "趋势分析师"
    weight = 0.35

    def analyze(self, df: pd.DataFrame, df_result: pd.DataFrame,
                signal_info: dict) -> AgentReport:
        details = []
        score = 0
        closes = df['close']

        if len(closes) < 20:
            return AgentReport(
                agent="TrendAnalyst", role=self.role, score=0, confidence=0,
                summary="数据不足，无法进行趋势分析", details=["需要至少20个交易日数据"]
            )

        # 均线计算
        ma5 = closes.rolling(5).mean().iloc[-1]
        ma10 = closes.rolling(10).mean().iloc[-1]
        ma20 = closes.rolling(20).mean().iloc[-1]
        current_price = closes.iloc[-1]

        # 均线排列
        if current_price > ma5 > ma10 > ma20:
            details.append("价格 > MA5 > MA10 > MA20，多头排列（+25分）")
            score += 25
        elif current_price < ma5 < ma10 < ma20:
            details.append("价格 < MA5 < MA10 < MA20，空头排列（-25分）")
            score -= 25
        elif current_price > ma5 and ma5 > ma10:
            details.append("短期均线多头排列（+10分）")
            score += 10
        elif current_price < ma5 and ma5 < ma10:
            details.append("短期均线空头排列（-10分）")
            score -= 10
        else:
            details.append("均线交叉缠绕，方向不明确")

        # MA5 与 MA10 金叉/死叉
        ma5_prev = closes.rolling(5).mean().iloc[-2]
        ma10_prev = closes.rolling(10).mean().iloc[-2]
        if ma5_prev <= ma10_prev and ma5 > ma10:
            details.append("MA5 刚刚上穿 MA10，金叉信号（+15分）")
            score += 15
        elif ma5_prev >= ma10_prev and ma5 < ma10:
            details.append("MA5 刚刚下穿 MA10，死叉信号（-15分）")
            score -= 15

        # 支撑和阻力
        recent_20_high = df['high'].tail(20).max()
        recent_20_low = df['low'].tail(20).min()
        dist_to_resist = (recent_20_high / current_price - 1) * 100
        dist_to_support = (current_price / recent_20_low - 1) * 100

        if dist_to_support < 5:
            details.append(f"距离20日最低支撑仅 {dist_to_support:.1f}%，接近支撑位（+10分）")
            score += 10
        if dist_to_resist < 5:
            details.append(f"距离20日最高阻力仅 {dist_to_resist:.1f}%，接近阻力位（-10分）")
            score -= 10

        # 近期高低点趋势
        first_10_high = df['high'].head(10).max()
        last_10_high = df['high'].tail(10).max()
        first_10_low = df['low'].head(10).min()
        last_10_low = df['low'].tail(10).min()

        if last_10_high > first_10_high and last_10_low > first_10_low:
            details.append("高低点均上移，上升趋势确认（+15分）")
            score += 15
        elif last_10_high < first_10_high and last_10_low < first_10_low:
            details.append("高低点均下移，下降趋势确认（-15分）")
            score -= 15

        # 收盘价在当日的位置
        if len(df) >= 5:
            position_ratios = []
            for i in range(-5, 0):
                o, h, l, c = df.iloc[i][['open', 'high', 'low', 'close']]
                if h != l:
                    position_ratios.append((c - l) / (h - l))
            avg_position = np.mean(position_ratios) if position_ratios else 0.5
            if avg_position > 0.7:
                details.append(f"近5日收盘价平均位于日内的 {avg_position:.0%} 高位，强势（+8分）")
                score += 8
            elif avg_position < 0.3:
                details.append(f"近5日收盘价平均位于日内的 {avg_position:.0%} 低位，弱势（-8分）")
                score -= 8

        score = max(-100, min(100, score))
        confidence = min(85, 45 + abs(score) // 2)

        return AgentReport(
            agent="TrendAnalyst",
            role=self.role,
            score=score,
            confidence=confidence,
            summary=f"均线{'多头' if score > 10 else '空头' if score < -10 else '震荡'}排列，趋势得分 {score}",
            details=details,
            key_metrics={'ma5': round(ma5, 2), 'ma10': round(ma10, 2), 'ma20': round(ma20, 2),
                         'support': round(recent_20_low, 2), 'resistance': round(recent_20_high, 2)}
        )


# ═══════════════════════════════════════════════════════════════
# Research Team — 多空辩论
# ═══════════════════════════════════════════════════════════════

class BullResearcher:
    """多头研究员 — 收集所有看涨证据"""

    role = "多头研究员"

    def research(self, analyst_reports: list[AgentReport]) -> AgentReport:
        bull_points = []
        total_positive = 0

        for r in analyst_reports:
            if r.score > 0:
                bull_points.append(f"[{r.role}] {r.summary}（得分: {r.score}）")
                total_positive += r.score
            for d in r.details:
                if '+' in d and '分）' in d:
                    bull_points.append(f"  → {d.split('（')[0]}")

        score = min(100, total_positive // 2 + 20) if bull_points else 10
        confidence = min(90, 40 + len(bull_points) * 8)

        return AgentReport(
            agent="BullResearcher",
            role=self.role,
            score=score,
            confidence=confidence,
            summary=f"多头论点 {len(bull_points)} 条，综合看多得分 {score}",
            details=bull_points[:8] if bull_points else ["未发现明显的看涨信号"]
        )


class BearResearcher:
    """空头研究员 — 收集所有看跌证据"""

    role = "空头研究员"

    def research(self, analyst_reports: list[AgentReport]) -> AgentReport:
        bear_points = []
        total_negative = 0

        for r in analyst_reports:
            if r.score < 0:
                bear_points.append(f"[{r.role}] {r.summary}（得分: {r.score}）")
                total_negative += abs(r.score)
            for d in r.details:
                if '-' in d and '分）' in d:
                    bear_points.append(f"  → {d.split('（')[0]}")

        score = -min(100, total_negative // 2 + 20) if bear_points else -10
        confidence = min(90, 40 + len(bear_points) * 8)

        return AgentReport(
            agent="BearResearcher",
            role=self.role,
            score=score,
            confidence=confidence,
            summary=f"空头论点 {len(bear_points)} 条，综合看空得分 {score}",
            details=bear_points[:8] if bear_points else ["未发现明显的看跌信号"]
        )


# ═══════════════════════════════════════════════════════════════
# Research Manager — 辩论裁判
# ═══════════════════════════════════════════════════════════════

class ResearchManager:
    """研究经理 — 权衡多空双方论据，给出综合判断"""

    role = "研究经理"

    def debate(self, bull: AgentReport, bear: AgentReport,
               analysts: list[AgentReport]) -> dict:
        bull_score = abs(bull.score)
        bear_score = abs(bear.score)
        total = bull_score + bear_score

        if total > 0:
            bull_ratio = bull_score / total
        else:
            bull_ratio = 0.5

        # 多空力量对比
        if bull_ratio > 0.65:
            verdict = "多头明显占优"
            net_score = bull_score - bear_score
        elif bull_ratio > 0.50:
            verdict = "多头略占上风"
            net_score = bull_score - bear_score
        elif bull_ratio > 0.35:
            verdict = "空头略占上风"
            net_score = -(bear_score - bull_score)
        else:
            verdict = "空头明显占优"
            net_score = -(bear_score - bull_score)

        # 分析师一致性检查
        analyst_scores = [a.score for a in analysts]
        positive_count = sum(1 for s in analyst_scores if s > 10)
        negative_count = sum(1 for s in analyst_scores if s < -10)
        neutral_count = len(analyst_scores) - positive_count - negative_count

        if positive_count == len(analysts):
            consensus = "分析师一致看多"
        elif negative_count == len(analysts):
            consensus = "分析师一致看空"
        elif positive_count >= 2 and negative_count == 0:
            consensus = "分析师偏向看多"
        elif negative_count >= 2 and positive_count == 0:
            consensus = "分析师偏向看空"
        else:
            consensus = f"分析师存在分歧（{positive_count}多/{negative_count}空/{neutral_count}中）"

        details = [
            f"多空力量比: {bull_ratio:.0%} vs {1-bull_ratio:.0%}",
            f"净得分: {net_score:+d}",
            f"分析师共识: {consensus}",
            f"研判结论: {verdict}",
        ]

        return {
            'verdict': verdict,
            'consensus': consensus,
            'bull_ratio': bull_ratio,
            'net_score': net_score,
            'details': details,
        }


# ═══════════════════════════════════════════════════════════════
# Trader Agent — 交易决策
# ═══════════════════════════════════════════════════════════════

class TraderAgent:
    """交易员 — 根据研究结果制定交易计划"""

    role = "交易员"

    def decide(self, debate_result: dict, signal_info: dict,
               analysts: list[AgentReport]) -> AgentReport:
        net_score = debate_result['net_score']
        details = []

        # 加权综合得分
        weighted_score = sum(a.score * a.weight for a in analysts) if hasattr(analysts[0], 'weight') else net_score
        weighted_score = max(-100, min(100, weighted_score))

        if weighted_score >= 40:
            action = "强烈买入"
            plan = "可积极建仓，分批买入"
            score = 80
            details.append(f"加权得分 {weighted_score:.0f}，触发强烈买入信号")
        elif weighted_score >= 15:
            action = "买入"
            plan = "可适度建仓，控制节奏"
            score = 50
            details.append(f"加权得分 {weighted_score:.0f}，触发买入信号")
        elif weighted_score >= -15:
            action = "持有/观望"
            plan = "维持现有仓位，等待更明确信号"
            score = 0
            details.append(f"加权得分 {weighted_score:.0f}，触发观望信号")
        elif weighted_score >= -40:
            action = "卖出"
            plan = "建议逐步减仓"
            score = -50
            details.append(f"加权得分 {weighted_score:.0f}，触发卖出信号")
        else:
            action = "强烈卖出"
            plan = "建议止损离场"
            score = -80
            details.append(f"加权得分 {weighted_score:.0f}，触发强烈卖出信号")

        details.append(f"辩论结论: {debate_result['verdict']}")
        details.append(f"分析师共识: {debate_result['consensus']}")

        return AgentReport(
            agent="Trader",
            role=self.role,
            score=score,
            confidence=min(90, 50 + abs(weighted_score) // 2),
            summary=f"交易决策: {action} — {plan}",
            details=details,
            key_metrics={'action': action, 'plan': plan, 'weighted_score': round(weighted_score, 1)}
        )


# ═══════════════════════════════════════════════════════════════
# Risk Manager — 风险评估
# ═══════════════════════════════════════════════════════════════

class RiskManager:
    """风险管理 — 评估风险水平和仓位建议"""

    role = "风险管理"

    def evaluate(self, df: pd.DataFrame, trader_report: AgentReport,
                 analysts: list[AgentReport]) -> AgentReport:
        closes = df['close']
        details = []
        risk_score = 0  # 0=低风险, 越高越危险

        # 波动率风险
        if len(closes) >= 20:
            daily_ret = closes.pct_change().tail(20)
            vol = daily_ret.std() * 100
            if vol > 4:
                details.append(f"波动率 {vol:.2f}% 极高（+30风险分）")
                risk_score += 30
            elif vol > 2.5:
                details.append(f"波动率 {vol:.2f}% 偏高（+20风险分）")
                risk_score += 20
            elif vol > 1.5:
                details.append(f"波动率 {vol:.2f}% 适中（+10风险分）")
                risk_score += 10
            else:
                details.append(f"波动率 {vol:.2f}% 较低（+0风险分）")

        # 最大回撤风险
        if len(closes) >= 20:
            rolling_max = closes.rolling(20).max()
            drawdown = (closes.iloc[-1] / rolling_max.iloc[-1] - 1) * 100
            if drawdown < -15:
                details.append(f"20日最大回撤 {drawdown:.1f}%，回撤很深（+25风险分）")
                risk_score += 25
            elif drawdown < -8:
                details.append(f"20日最大回撤 {drawdown:.1f}%，回撤较大（+15风险分）")
                risk_score += 15
            elif drawdown < -3:
                details.append(f"20日最大回撤 {drawdown:.1f}%，轻度回撤（+5风险分）")
                risk_score += 5

        # 连续涨跌风险
        if len(closes) >= 8:
            consecutive = 0
            for i in range(-1, -9, -1):
                if (closes.iloc[i] - closes.iloc[i-1]) * (closes.iloc[-1] - closes.iloc[-2]) > 0:
                    consecutive += 1
                else:
                    break
            if consecutive >= 6:
                direction = "上涨" if closes.iloc[-1] > closes.iloc[-2] else "下跌"
                details.append(f"连续{consecutive}日{direction}，反转风险高（+15风险分）")
                risk_score += 15

        # 成交量异常
        if 'volume' in df.columns and len(df) >= 20:
            volumes = df['volume']
            avg_vol = volumes.tail(20).mean()
            latest_vol = volumes.iloc[-1]
            if avg_vol > 0 and latest_vol / avg_vol > 3:
                details.append("成交量异常放大，存在不确定性（+10风险分）")
                risk_score += 10

        # 风险等级
        if risk_score >= 50:
            risk_level = "高"
            position = "建议仓位不超过 20%"
        elif risk_score >= 25:
            risk_level = "中"
            position = "建议仓位控制在 30%-50%"
        else:
            risk_level = "低"
            position = "可正常仓位操作（50%-70%）"

        details.append(f"综合风险评分: {risk_score}/100，等级: {risk_level}")

        return AgentReport(
            agent="RiskManager",
            role=self.role,
            score=-risk_score,  # 转换为 -100~+100 体系
            confidence=min(85, 40 + risk_score // 2),
            summary=f"风险评估: {risk_level}风险 — {position}",
            details=details,
            key_metrics={'risk_score': risk_score, 'risk_level': risk_level,
                         'position': position}
        )


# ═══════════════════════════════════════════════════════════════
# Portfolio Manager — 最终决策者
# ═══════════════════════════════════════════════════════════════

class PortfolioManager:
    """投资组合经理 — 综合所有信息做出最终决定"""

    role = "投资组合经理"

    def final_decision(self, code: str, name: str, analysts: list[AgentReport],
                       bull: AgentReport, bear: AgentReport,
                       debate_result: dict, trader: AgentReport,
                       risk: AgentReport, signal_info: dict) -> FinalReport:
        caveats = []

        # 计算综合得分：分析师加权 + 交易员 + 风险
        analyst_weights = {'TechnicalAnalyst': 0.35, 'SentimentAnalyst': 0.30, 'TrendAnalyst': 0.35}
        analyst_score = sum(a.score * analyst_weights.get(a.agent, 0.25) for a in analysts)
        composite = analyst_score * 0.45 + trader.score * 0.35 + risk.score * 0.20
        composite = max(-100, min(100, composite))

        # 置信度 = 分析师平均置信度 × 一致性系数
        avg_confidence = np.mean([a.confidence for a in analysts])
        agreement = abs(debate_result['bull_ratio'] - 0.5) * 2  # 0=完全分歧, 1=完全一致
        confidence = int(max(avg_confidence, 30) * 0.7 + agreement * 30)

        # 最终建议
        if composite >= 50:
            recommendation = "强烈买入"
        elif composite >= 20:
            recommendation = "买入"
        elif composite >= -10:
            recommendation = "持有"
            caveats.append("多空均衡，建议持有观望")
        elif composite >= -50:
            recommendation = "卖出"
        else:
            recommendation = "强烈卖出"

        # 注意事项
        if debate_result['bull_ratio'] > 0.4 and debate_result['bull_ratio'] < 0.6:
            caveats.append("多空分歧较大，建议控制仓位等待方向确认")
        if risk.key_metrics.get('risk_level') == '高':
            caveats.append("当前风险较高，即使看多也应控制仓位")
        if abs(analyst_score) < 10:
            caveats.append("分析师信号较弱，本次判断置信度有限")

        # 检查与导数信号的差异
        deriv_signal = signal_info.get('signal', '')
        if deriv_signal in ('买入', '卖出') and recommendation not in (deriv_signal, f"强烈{deriv_signal}"):
            caveats.append(f"注意：多智能体结论（{recommendation}）与传统导数信号（{deriv_signal}）存在差异")

        return FinalReport(
            code=code,
            name=name,
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            recommendation=recommendation,
            confidence=min(95, max(10, confidence)),
            risk_level=risk.key_metrics.get('risk_level', '中'),
            position_suggestion=risk.key_metrics.get('position', '—'),
            bull_score=abs(bull.score),
            bear_score=abs(bear.score),
            agent_reports=analysts + [bull, bear, trader, risk],
            debate_summary=f"{debate_result['verdict']}（{debate_result['consensus']}）",
            caveats=caveats,
        )


# ═══════════════════════════════════════════════════════════════
# 主流水线 — 编排所有 Agent
# ═══════════════════════════════════════════════════════════════

def run_multi_agent_analysis(code: str, days: int = 200,
                              smooth_method: str = 'ema',
                              smooth_period: int = 12,
                              eps: float = 0.01) -> Optional[FinalReport]:
    """运行完整的多智能体分析流水线"""

    # Step 1: 获取数据
    df = get_stock_data(code, days=days)
    if df is None or df.empty:
        return None

    # Step 2: 计算导数 + 传统信号（复用现有逻辑）
    df_result = calculate_derivatives(df, smooth_method=smooth_method,
                                       smooth_period=smooth_period, eps=eps)
    signal_info = generate_signal(df_result, eps=eps)

    # Step 3: 获取股票名称
    name = get_stock_name(code)

    # Step 4: Analyst Team — 并行分析
    technical = TechnicalAnalyst().analyze(df, df_result, signal_info)
    sentiment = SentimentAnalyst().analyze(df, df_result, signal_info)
    trend = TrendAnalyst().analyze(df, df_result, signal_info)
    analysts = [technical, sentiment, trend]

    # Step 5: Research Team — 多空辩论
    bull = BullResearcher().research(analysts)
    bear = BearResearcher().research(analysts)
    debate_result = ResearchManager().debate(bull, bear, analysts)

    # Step 6: Trader — 交易决策
    trader = TraderAgent().decide(debate_result, signal_info, analysts)

    # Step 7: Risk Manager — 风险评估
    risk = RiskManager().evaluate(df, trader, analysts)

    # Step 8: Portfolio Manager — 最终决策
    final = PortfolioManager().final_decision(
        code, name, analysts, bull, bear, debate_result, trader, risk, signal_info
    )

    return final
