"""
A股分析模块 — 主流水线

参考 TradingAgents 的 graph.propagate 编排模式，
串联：数据获取 → 分析师团队 → 研究员辩论 → 组合经理决策 → 最终报告
"""

import logging
import numpy as np
from datetime import datetime
from typing import Optional

from .config import SCORE_THRESHOLDS
from .schemas import (
    StockBundle, AnalystOpinion, DebateRecord,
    AStockRecommendation, AnalysisReport,
)
from .data_layer import fetch_stock_bundle, fetch_stock_bundles, fetch_policy_news
from .analysts import (
    AShareFundamentalAnalyst,
    AShareSentimentAnalyst,
    AShareNewsPolicyAnalyst,
    AShareTechnicalAnalyst,
    AShareDebateManager,
)

logger = logging.getLogger(__name__)


class AShareAnalysisPipeline:
    """A股多智能体分析流水线 — 单支持/批量分析"""

    def __init__(self):
        self.fundamental_analyst = AShareFundamentalAnalyst()
        self.sentiment_analyst = AShareSentimentAnalyst()
        self.news_analyst = AShareNewsPolicyAnalyst()
        self.technical_analyst = AShareTechnicalAnalyst()
        self.debate_manager = AShareDebateManager()

    def analyze_single(self, symbol: str, price_data: dict = None) -> Optional[AStockRecommendation]:
        """分析单支持股票，返回推荐"""
        bundle = fetch_stock_bundle(symbol)
        if bundle is None or bundle.quote is None:
            logger.warning(f"无法获取 {symbol} 数据，跳过分析")
            return None

        return self._analyze_from_bundle(bundle, price_data)

    def analyze_batch(self, symbols: list[str]) -> AnalysisReport:
        """批量分析，生成完整报告"""
        bundles = fetch_stock_bundles(symbols)

        recommendations = []
        all_opinions = {}
        all_debates = {}

        for symbol in symbols:
            bundle = bundles.get(symbol)
            if bundle is None or bundle.quote is None:
                continue

            rec = self._analyze_from_bundle(bundle)
            if rec:
                recommendations.append(rec)

        # 分类
        bullish = [r for r in recommendations if r.category == "看好"]
        cautious = [r for r in recommendations if r.category == "谨慎持有"]
        bearish = [r for r in recommendations if r.category == "不推荐"]

        # 排序：看好按置信度降序，不推荐按置信度降序
        bullish.sort(key=lambda x: x.confidence, reverse=True)
        cautious.sort(key=lambda x: x.confidence, reverse=True)
        bearish.sort(key=lambda x: x.confidence, reverse=True)

        # 市场概览
        sentiment = bundles[symbols[0]].market_sentiment if symbols and symbols[0] in bundles else None
        overview = self._generate_overview(sentiment, len(bullish), len(cautious), len(bearish))

        # 政策影响
        policy_news = fetch_policy_news(limit=10)
        policy_summary = self._summarize_policy(policy_news)

        return AnalysisReport(
            generated_at=datetime.now().isoformat(),
            stocks_analyzed=len(recommendations),
            market_overview=overview,
            sentiment_summary=self._sentiment_text(sentiment),
            policy_impact=policy_summary,
            bullish=bullish,
            cautious=cautious,
            bearish=bearish,
            analyst_opinions=all_opinions,
            debate_records=all_debates,
        )

    def _analyze_from_bundle(self, bundle: StockBundle,
                              price_data: dict = None) -> AStockRecommendation:
        """从 StockBundle 运行完整分析流水线"""
        # Phase 1: 4位分析师并行分析
        op1 = self.fundamental_analyst.analyze(bundle)
        op2 = self.sentiment_analyst.analyze(bundle)
        op3 = self.news_analyst.analyze(bundle)
        op4 = self.technical_analyst.analyze(bundle, price_data)
        opinions = [op1, op2, op3, op4]

        # Phase 2: 研究员辩论
        debate = self.debate_manager.debate(opinions)

        # Phase 3: 综合评分
        composite = sum(o.score * o.confidence / 100 for o in opinions) / len(opinions)
        composite = max(-100, min(100, round(composite)))

        # Phase 4: 分类
        if composite >= SCORE_THRESHOLDS["bullish"]:
            category = "看好"
        elif composite >= SCORE_THRESHOLDS["cautious"]:
            category = "谨慎持有"
        else:
            category = "不推荐"

        # 汇总理由
        reasons = []
        risk_points = []
        for op in opinions:
            reasons.extend(op.key_points[:2])
            risk_points.extend(op.risk_flags[:1])

        # 去重
        reasons = list(dict.fromkeys(reasons))[:6]
        risk_points = list(dict.fromkeys(risk_points))[:5]

        confidence = int(np.mean([o.confidence for o in opinions]))

        # 建议买入区间
        quote = bundle.quote
        if quote and category == "看好":
            entry_low = round(quote.price * 0.92, 2)
            entry_high = round(quote.price * 0.98, 2)
        elif quote and category == "谨慎持有":
            entry_low = round(quote.price * 0.88, 2)
            entry_high = round(quote.price * 0.95, 2)
        else:
            entry_low = None
            entry_high = None

        return AStockRecommendation(
            symbol=bundle.symbol,
            name=bundle.name,
            category=category,
            reasons=reasons,
            confidence=confidence,
            suggested_entry_low=entry_low,
            suggested_entry_high=entry_high,
            risk_points=risk_points if category != "看好" else None,
            analyst_consensus=[o.summary for o in opinions],
            debate_verdict=debate["verdict"],
            composite_score=composite,
        )

    def _generate_overview(self, sentiment, n_bullish, n_cautious, n_bearish) -> str:
        parts = []
        if sentiment and sentiment.limit_up_count is not None:
            up = sentiment.limit_up_count or 0
            down = sentiment.limit_down_count or 0
            if up > 80:
                parts.append(f"市场活跃，涨停{up}家/跌停{down}家")
            elif down > 30:
                parts.append(f"情绪偏弱，涨停{up}家/跌停{down}家")
            else:
                parts.append(f"情绪平稳，涨停{up}家/跌停{down}家")
            if sentiment.bomb_rate is not None:
                parts.append(f"炸板率{sentiment.bomb_rate:.0f}%")
        else:
            parts.append("市场整体情绪未获取，以下为分析结果")
        if n_bullish > 0 or n_cautious > 0 or n_bearish > 0:
            parts.append(f"分析结果：看好{n_bullish}支，谨慎{n_cautious}支，不推荐{n_bearish}支")
        return "；".join(parts)

    def _sentiment_text(self, sentiment) -> str:
        if sentiment is None:
            return "情绪数据暂缺，请检查网络连接"
        parts = []
        if sentiment.limit_up_count is not None:
            parts.append(f"涨停{sentiment.limit_up_count}家")
        if sentiment.limit_down_count is not None:
            parts.append(f"跌停{sentiment.limit_down_count}家")
        if sentiment.bomb_rate is not None:
            parts.append(f"炸板率{sentiment.bomb_rate:.0f}%")
        if not parts:
            return "市场情绪数据获取中，请稍后重试"
        return "，".join(parts)

    def _summarize_policy(self, news_list: list) -> str:
        if not news_list:
            return "政策新闻数据暂缺，可参考下方分析师对政策影响的评估"
        titles = [n.title[:60] for n in news_list[:5]]
        return "；".join(titles)


def run_a_share_analysis(symbols: list[str]) -> Optional[AnalysisReport]:
    """便捷入口：运行A股多智能体分析"""
    pipeline = AShareAnalysisPipeline()
    return pipeline.analyze_batch(symbols)
