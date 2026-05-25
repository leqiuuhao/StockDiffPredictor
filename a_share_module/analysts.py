"""
A股分析模块 — 分析师 Agent 团队

参考 TradingAgents 的 Analyst Team 架构，4 位 A 股专属分析师：
  - A股基本面分析师：PE/PB分位数、北向持仓、股权质押、商誉
  - A股舆情分析师：股吧情绪、游资炒作、社交热度
  - A股新闻政策分析师：国内政策影响评级、受益标的识别
  - A股技术分析师：打板连板、涨停溢价、成交量结构
"""

import re
import logging
import numpy as np
from datetime import datetime

from .config import ANALYST_WEIGHTS, A_SHARE_SPECIFICS, POLICY_KEYWORDS
from .schemas import (
    StockBundle, FinanceData, MoneyFlowData, SentimentData,
    NewsItem, QuoteData, AnalystOpinion,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# 共享工具函数
# ═══════════════════════════════════════════════════════════════

def _clamp_score(v: int, lo: int = -100, hi: int = 100) -> int:
    return max(lo, min(hi, v))


# ═══════════════════════════════════════════════════════════════
# 1. A股基本面分析师
# ═══════════════════════════════════════════════════════════════

class AShareFundamentalAnalyst:
    """A股基本面分析师 — PE/PB分位数、北向资金、质押、商誉"""

    role = "A股基本面分析师"
    weight = ANALYST_WEIGHTS["fundamental"]

    def analyze(self, bundle: StockBundle) -> AnalystOpinion:
        fin = bundle.finance or FinanceData(symbol=bundle.symbol)
        flow = bundle.money_flow or MoneyFlowData(symbol=bundle.symbol)
        points = []
        risks = []
        score = 0

        # --- PE 分析 ---
        if fin.pe is not None:
            if fin.pe < 0:
                points.append(f"PE为负（{fin.pe:.1f}），公司处于亏损状态")
                risks.append("净利润为负，基本面承压")
                score -= 25
            elif fin.pe < 15:
                points.append(f"PE={fin.pe:.1f}，估值偏低（<15倍），具备安全边际")
                score += 20
            elif fin.pe < 30:
                points.append(f"PE={fin.pe:.1f}，估值适中")
                score += 5
            elif fin.pe < 60:
                points.append(f"PE={fin.pe:.1f}，估值偏高（>30倍），需业绩支撑")
                risks.append("估值偏高，杀估值风险")
                score -= 10
            else:
                points.append(f"PE={fin.pe:.1f}，估值极高（>60倍），泡沫风险")
                risks.append("超高估值无业绩支撑")
                score -= 25

        # --- PB 分析 ---
        if fin.pb is not None:
            if fin.pb < 1:
                points.append(f"PB={fin.pb:.2f}，破净状态，估值修复潜力")
                score += 10
            elif fin.pb > 8:
                points.append(f"PB={fin.pb:.2f}，市净率极高")
                risks.append("市净率过高")
                score -= 10

        # --- ROE 分析 ---
        if fin.roe is not None:
            if fin.roe > 20:
                points.append(f"ROE={fin.roe:.1f}%，盈利能力优秀（>20%）")
                score += 15
            elif fin.roe > 10:
                points.append(f"ROE={fin.roe:.1f}%，盈利能力良好")
                score += 8
            elif fin.roe > 0:
                points.append(f"ROE={fin.roe:.1f}%，盈利能力一般")
            else:
                points.append(f"ROE={fin.roe:.1f}%，盈利能力较差")
                risks.append("ROE为负，资本回报效率低")
                score -= 10

        # --- 营收 / 利润增速 ---
        if fin.revenue_growth is not None:
            if fin.revenue_growth > 30:
                points.append(f"营收增速 {fin.revenue_growth:.1f}%，高增长")
                score += 12
            elif fin.revenue_growth > 10:
                points.append(f"营收增速 {fin.revenue_growth:.1f}%，稳健增长")
                score += 5
            elif fin.revenue_growth < 0:
                points.append(f"营收增速 {fin.revenue_growth:.1f}%，负增长")
                risks.append("营收负增长，主业萎缩")
                score -= 15

        if fin.profit_growth is not None:
            if fin.profit_growth > 50:
                points.append(f"净利润增速 {fin.profit_growth:.1f}%，爆发式增长")
                score += 12
            elif fin.profit_growth > 20:
                points.append(f"净利润增速 {fin.profit_growth:.1f}%，较快增长")
                score += 5
            elif fin.profit_growth < -20:
                points.append(f"净利润增速 {fin.profit_growth:.1f}%，大幅下滑")
                risks.append("业绩大幅下滑，盈利恶化")
                score -= 18

        # --- 资产负债率 ---
        if fin.debt_ratio is not None:
            if fin.debt_ratio > A_SHARE_SPECIFICS["debt_ratio_warning"]:
                risks.append(f"资产负债率 {fin.debt_ratio:.1f}%，超过警戒线70%")
                score -= 10

        # --- 北向资金 ---
        if flow.northbound_holding_pct is not None:
            if flow.northbound_holding_pct >= 5:
                points.append(f"北向资金持仓 {flow.northbound_holding_pct:.1f}%，外资重仓")
                score += 10
            if flow.northbound_change_5d and flow.northbound_change_5d > 0.5:
                points.append("北向资金近期持续加仓（+5分）")
                score += 5
            elif flow.northbound_change_5d and flow.northbound_change_5d < -0.5:
                risks.append("北向资金近期持续减仓")
                score -= 5

        # --- 主力资金 ---
        if flow.main_net_inflow_20d > 0:
            points.append(f"近20日主力净流入 {flow.main_net_inflow_20d:.0f}万元")
            score += 8
        elif flow.main_net_inflow_20d < -10000:
            risks.append(f"近20日主力持续流出 {abs(flow.main_net_inflow_20d):.0f}万元")
            score -= 12

        score = _clamp_score(score)
        confidence = min(90, 40 + abs(score) // 2)

        return AnalystOpinion(
            analyst_name="AShareFundamentalAnalyst",
            analyst_role=self.role,
            score=score,
            confidence=confidence,
            summary=f"基本面综合得分 {score:+d}，{'偏多' if score > 10 else '偏空' if score < -10 else '中性'}",
            key_points=points,
            risk_flags=risks,
            data_evidence={
                "pe": fin.pe, "pb": fin.pb, "roe": fin.roe,
                "revenue_growth": fin.revenue_growth,
                "profit_growth": fin.profit_growth,
                "main_flow_20d": flow.main_net_inflow_20d,
            },
        )


# ═══════════════════════════════════════════════════════════════
# 2. A股舆情分析师
# ═══════════════════════════════════════════════════════════════

class AShareSentimentAnalyst:
    """A股舆情分析师 — 市场情绪、散户热度、游资炒作"""

    role = "A股舆情分析师"
    weight = ANALYST_WEIGHTS["sentiment"]

    def analyze(self, bundle: StockBundle) -> AnalystOpinion:
        sent = bundle.market_sentiment or SentimentData()
        quote = bundle.quote
        points = []
        risks = []
        score = 0

        # --- 涨停跌停家数 ---
        if sent.limit_up_count is not None and sent.limit_down_count is not None:
            ratio = sent.limit_up_count / max(sent.limit_down_count, 1)
            if ratio > 3:
                points.append(f"涨停 {sent.limit_up_count} 家 vs 跌停 {sent.limit_down_count} 家，市场情绪亢奋")
                score += 10
            elif ratio > 1.5:
                points.append(f"涨停 {sent.limit_up_count} / 跌停 {sent.limit_down_count}，情绪偏暖")
                score += 5
            elif ratio < 0.5:
                points.append(f"跌停 {sent.limit_down_count} 家远超涨停 {sent.limit_up_count} 家，恐慌情绪")
                risks.append("市场恐慌情绪蔓延")
                score -= 15

        # --- 炸板率 ---
        if sent.bomb_rate is not None:
            if sent.bomb_rate > 40:
                points.append(f"炸板率 {sent.bomb_rate:.0f}%，打板风险极高")
                risks.append("高炸板率，追涨风险大")
                score -= 8
            elif sent.bomb_rate < 20:
                points.append(f"炸板率 {sent.bomb_rate:.0f}%，封板质量好")
                score += 5

        # --- 融资融券 ---
        if sent.margin_balance is not None:
            points.append(f"当前融资余额约 {sent.margin_balance:.0f} 亿")

        # --- 个股换手率 ---
        if quote and quote.turnover_rate > 0:
            if quote.turnover_rate > 20:
                points.append(f"换手率 {quote.turnover_rate:.1f}%，交投极度活跃（游资炒作迹象）")
                risks.append("超高换手率，游资一日游风险")
                score -= 5
            elif quote.turnover_rate > 10:
                points.append(f"换手率 {quote.turnover_rate:.1f}%，交投活跃")
                score += 3
            elif quote.turnover_rate < 1:
                points.append(f"换手率 {quote.turnover_rate:.1f}%，交投清淡")
                score -= 3

        # --- 涨跌停状态 ---
        if quote:
            if quote.is_limit_up:
                points.append("当前封涨停板，市场追捧热度极高")
                score += 15
                risks.append("涨停板追入注意次日溢价风险")
            elif quote.is_limit_down:
                points.append("当前封跌停板，恐慌抛售中")
                risks.append("跌停板流动性枯竭，难以卖出")
                score -= 20

        score = _clamp_score(score)
        confidence = min(85, 35 + abs(score) // 2)

        return AnalystOpinion(
            analyst_name="AShareSentimentAnalyst",
            analyst_role=self.role,
            score=score,
            confidence=confidence,
            summary=f"舆情/情绪得分 {score:+d}，{'情绪偏多' if score > 8 else '情绪偏空' if score < -8 else '情绪中性'}",
            key_points=points,
            risk_flags=risks,
            data_evidence={
                "limit_up_count": sent.limit_up_count,
                "limit_down_count": sent.limit_down_count,
                "bomb_rate": sent.bomb_rate,
                "turnover_rate": quote.turnover_rate if quote else None,
            },
        )


# ═══════════════════════════════════════════════════════════════
# 3. A股新闻政策分析师
# ═══════════════════════════════════════════════════════════════

class AShareNewsPolicyAnalyst:
    """A股新闻政策分析师 — 政策影响评级、受益标的识别"""

    role = "A股新闻政策分析师"
    weight = ANALYST_WEIGHTS["news_policy"]

    def analyze(self, bundle: StockBundle) -> AnalystOpinion:
        news_list = bundle.related_news or []
        points = []
        risks = []
        score = 0
        evidence = {"news_count": len(news_list), "major_impact": 0, "policy_hits": []}

        for n in news_list:
            title = n.title

            # 匹配重大政策关键词
            for kw in POLICY_KEYWORDS.get("重大", []):
                if kw in title:
                    evidence["major_impact"] += 1
                    evidence["policy_hits"].append(f"重大: {kw} → {title[:50]}")
                    if n.sentiment == "利好":
                        points.append(f"重大政策利好: {title[:60]}")
                        score += 20
                    elif n.sentiment == "利空":
                        risks.append(f"重大政策利空: {title[:60]}")
                        score -= 20
                    else:
                        points.append(f"重大政策: {title[:60]}（影响待评估）")
                    break

            # 匹配行业政策关键词
            for kw in POLICY_KEYWORDS.get("行业影响", []):
                if kw in title:
                    evidence["policy_hits"].append(f"行业: {kw} → {title[:50]}")
                    if n.sentiment == "利好":
                        points.append(f"行业利好: {title[:60]}")
                        score += 10
                    elif n.sentiment == "利空":
                        risks.append(f"行业利空: {title[:60]}")
                        score -= 10
                    break

        # 无新闻时默认中性
        if not news_list:
            points.append("近期无重大相关新闻，信息面平静")

        score = _clamp_score(score)
        confidence = min(80, 30 + len(evidence.get("policy_hits", [])) * 10)

        return AnalystOpinion(
            analyst_name="AShareNewsPolicyAnalyst",
            analyst_role=self.role,
            score=score,
            confidence=confidence,
            summary=f"新闻政策得分 {score:+d}，重大影响 {evidence['major_impact']} 条",
            key_points=points,
            risk_flags=risks,
            data_evidence=evidence,
        )


# ═══════════════════════════════════════════════════════════════
# 4. A股技术分析师
# ═══════════════════════════════════════════════════════════════

class AShareTechnicalAnalyst:
    """A股技术分析师 — 打板连板、涨停溢价、A股特色技术指标"""

    role = "A股技术分析师"
    weight = ANALYST_WEIGHTS["technical"]

    def analyze(self, bundle: StockBundle, price_data: dict = None) -> AnalystOpinion:
        """
        price_data 可选字典:
          - consecutive_boards: 连板高度
          - prev_limit_up_ret: 昨日涨停今日表现 %
          - vol_pct_rank: 成交量在全市场占比
          - macd_signal: MACD信号
          - kdj_signal: KDJ信号
        """
        points = []
        risks = []
        score = 0
        quote = bundle.quote
        pd = price_data or {}

        # --- 连板高度 ---
        consecutive = pd.get("consecutive_boards", 0)
        if consecutive >= 5:
            points.append(f"连板高度 {consecutive} 板，妖股特征，短线情绪标杆")
            risks.append(f"已 {consecutive} 连板，追高风险极大，注意特停风险")
            score += 10
        elif consecutive >= 3:
            points.append(f"{consecutive} 连板，短线强势")
            score += 15
        elif consecutive == 0:
            points.append("无连板，非短线炒作标的")

        # --- 涨停溢价 ---
        prev_ret = pd.get("prev_limit_up_ret", None)
        if prev_ret is not None:
            if prev_ret > 5:
                points.append(f"昨日涨停今日溢价 {prev_ret:.1f}%，打板赚钱效应好")
                score += 10
            elif prev_ret < -3:
                points.append(f"昨日涨停今日 {prev_ret:.1f}%，打板吃面，情绪退潮")
                risks.append("涨停溢价为负，打板亏钱效应")
                score -= 10

        # --- 成交量占比 ---
        vol_rank = pd.get("vol_pct_rank", 0)
        if vol_rank > 5:
            points.append(f"成交量占全市场 {vol_rank:.1f}%，资金高度关注")
            score += 5

        # --- MACD ---
        macd = pd.get("macd_signal", "中性")
        if macd == "买入":
            points.append("MACD 发出买入信号")
            score += 10
        elif macd == "卖出":
            risks.append("MACD 发出卖出信号")
            score -= 10

        # --- KDJ ---
        kdj = pd.get("kdj_signal", "中性")
        if kdj == "买入":
            points.append("KDJ 发出买入信号")
            score += 8
        elif kdj == "卖出":
            risks.append("KDJ 发出卖出信号")
            score -= 8

        # --- 涨跌幅 ---
        if quote:
            if quote.change_pct > 5:
                points.append(f"当日涨幅 {quote.change_pct:.1f}%，强势")
                score += 5
            elif quote.change_pct < -5:
                risks.append(f"当日跌幅 {quote.change_pct:.1f}%，弱势")
                score -= 5

        # --- 量比 ---
        if quote and quote.volume_ratio > 0:
            if quote.volume_ratio > 2:
                points.append(f"量比 {quote.volume_ratio:.1f}，放量明显")
                score += 5
            elif quote.volume_ratio < 0.5:
                points.append(f"量比 {quote.volume_ratio:.1f}，缩量")

        score = _clamp_score(score)
        confidence = min(85, 35 + abs(score) // 2)

        return AnalystOpinion(
            analyst_name="AShareTechnicalAnalyst",
            analyst_role=self.role,
            score=score,
            confidence=confidence,
            summary=f"技术面得分 {score:+d}，{'偏多' if score > 8 else '偏空' if score < -8 else '中性'}",
            key_points=points,
            risk_flags=risks,
            data_evidence={
                "consecutive_boards": consecutive,
                "prev_limit_up_ret": prev_ret,
                "macd_signal": macd,
                "kdj_signal": kdj,
            },
        )


# ═══════════════════════════════════════════════════════════════
# 研究员团队：多空辩论（简化版）
# ═══════════════════════════════════════════════════════════════

class AShareDebateManager:
    """A股研究员辩论 — 汇总多空观点做最终研判"""

    def debate(self, opinions: list[AnalystOpinion]) -> dict:
        bull_points = []
        bear_points = []
        bull_score = 0
        bear_score = 0

        for op in opinions:
            if op.score > 0:
                bull_points.extend([f"[{op.analyst_role}] {p}" for p in op.key_points])
                bull_score += abs(op.score) * op.confidence / 100
            else:
                bear_points.extend([f"[{op.analyst_role}] {p}" for p in op.key_points])
                bear_score += abs(op.score) * op.confidence / 100

            for r in op.risk_flags:
                bear_points.append(f"[{op.analyst_role}] ⚠️ {r}")
                bear_score += 5

        total = bull_score + bear_score + 1e-10
        bull_ratio = bull_score / total

        if bull_ratio > 0.6:
            verdict = "多头占优"
        elif bull_ratio < 0.4:
            verdict = "空头占优"
        else:
            verdict = "多空均衡"

        return {
            "bull_points": bull_points[:10],
            "bear_points": bear_points[:10],
            "bull_score": round(bull_score, 1),
            "bear_score": round(bear_score, 1),
            "verdict": verdict,
            "consensus": f"多头 {bull_score:.0f} vs 空头 {bear_score:.0f}，{verdict}",
        }
