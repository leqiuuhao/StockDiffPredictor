"""
A股专属多智能体分析模块 — a_share_module

参考 TradingAgents 架构，针对A股市场特殊性（涨跌停板、T+1、政策敏感、散户情绪）
定制的四分析师 + 研究员辩论 + 组合经理决策流水线。

使用方式:
    from a_share_module import run_a_share_analysis

    report = run_a_share_analysis(["000001", "600519", "300750"])
    for rec in report.bullish:
        print(rec.name, rec.confidence, rec.reasons)
"""

from .pipeline import AShareAnalysisPipeline, run_a_share_analysis
from .schemas import (
    QuoteData, FinanceData, MoneyFlowData, SentimentData,
    NewsItem, StockBundle, AnalystOpinion, DebateRecord,
    AStockRecommendation, AnalysisReport,
)
from .data_layer import (
    fetch_quote, fetch_finance, fetch_money_flow,
    fetch_market_sentiment, fetch_stock_news, fetch_policy_news,
    fetch_stock_bundle, fetch_stock_bundles,
)
from .analysts import (
    AShareFundamentalAnalyst,
    AShareSentimentAnalyst,
    AShareNewsPolicyAnalyst,
    AShareTechnicalAnalyst,
    AShareDebateManager,
)

__all__ = [
    "run_a_share_analysis",
    "AShareAnalysisPipeline",
    "AShareFundamentalAnalyst",
    "AShareSentimentAnalyst",
    "AShareNewsPolicyAnalyst",
    "AShareTechnicalAnalyst",
    "AShareDebateManager",
    "QuoteData", "FinanceData", "MoneyFlowData", "SentimentData",
    "NewsItem", "StockBundle", "AnalystOpinion",
    "AStockRecommendation", "AnalysisReport",
]
