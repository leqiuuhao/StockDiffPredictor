"""
A股分析模块 — Pydantic 输出 Schema（参考 TradingAgents 结构化输出风格）

严格定义分析师、研究员、组合经理的输入输出结构，
确保跨 Agent 传递的数据类型一致、可校验。
"""

from pydantic import BaseModel, Field
from typing import Optional, Literal
from datetime import datetime


# ── 市场数据 ─────────────────────────────────────────────────

class QuoteData(BaseModel):
    """实时行情"""
    symbol: str
    name: str
    price: float
    change_pct: float
    limit_up: float
    limit_down: float
    is_limit_up: bool = False
    is_limit_down: bool = False
    turnover_rate: float = 0.0
    volume_ratio: float = 0.0
    update_time: str = ""


class FinanceData(BaseModel):
    """财务数据"""
    symbol: str
    pe: Optional[float] = None
    pb: Optional[float] = None
    pe_percentile_10y: Optional[float] = None   # 10年PE分位数
    pb_percentile_10y: Optional[float] = None
    roe: Optional[float] = None
    revenue_growth: Optional[float] = None      # 营收增速 %
    profit_growth: Optional[float] = None       # 净利润增速 %
    debt_ratio: Optional[float] = None          # 资产负债率
    goodwill_ratio: Optional[float] = None      # 商誉占比


class MoneyFlowData(BaseModel):
    """资金流向"""
    symbol: str
    main_net_inflow: float = 0.0         # 主力净流入（万元）
    main_net_inflow_5d: float = 0.0      # 近5日
    main_net_inflow_20d: float = 0.0     # 近20日
    northbound_holding_pct: Optional[float] = None  # 北向资金持仓占比
    northbound_change_5d: Optional[float] = None    # 近5日北向变化


class SentimentData(BaseModel):
    """A股情绪数据"""
    margin_balance: Optional[float] = None       # 融资余额（亿）
    short_selling_balance: Optional[float] = None  # 融券余额（亿）
    limit_up_count: Optional[int] = None         # 涨停家数
    limit_down_count: Optional[int] = None       # 跌停家数
    bomb_rate: Optional[float] = None            # 炸板率 %
    eastmoney_sentiment: Optional[float] = None  # 东方财富情绪得分
    social_media_hype: Optional[str] = None      # 社交媒体炒作主题


class NewsItem(BaseModel):
    """新闻条目"""
    title: str
    source: str
    time: str
    url: str = ""
    category: Literal["政策", "行业", "公司", "市场"] = "行业"
    impact: Literal["重大", "一般", "微弱"] = "一般"
    sentiment: Literal["利好", "利空", "中性"] = "中性"
    affected_sectors: list[str] = Field(default_factory=list)


class StockBundle(BaseModel):
    """单支持股票的完整数据包"""
    symbol: str
    name: str
    quote: Optional[QuoteData] = None
    finance: Optional[FinanceData] = None
    money_flow: Optional[MoneyFlowData] = None
    market_sentiment: Optional[SentimentData] = None
    related_news: list[NewsItem] = Field(default_factory=list)
    fetched_at: str = Field(default_factory=lambda: datetime.now().isoformat())


# ── 分析师输出 ───────────────────────────────────────────────

class AnalystOpinion(BaseModel):
    analyst_name: str
    analyst_role: str
    score: int = Field(ge=-100, le=100, description="评分，正=看多，负=看空")
    confidence: int = Field(ge=0, le=100)
    summary: str
    key_points: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    data_evidence: dict = Field(default_factory=dict)


# ── 研究员辩论输出 ──────────────────────────────────────────

class DebateRecord(BaseModel):
    bull_points: list[str] = Field(default_factory=list)
    bear_points: list[str] = Field(default_factory=list)
    bull_score: int = 0
    bear_score: int = 0
    verdict: Literal["多头占优", "空头占优", "多空均衡"] = "多空均衡"
    consensus: str = ""


# ── 最终推荐 ────────────────────────────────────────────────

class AStockRecommendation(BaseModel):
    symbol: str
    name: str
    category: Literal["看好", "谨慎持有", "不推荐"]
    reasons: list[str] = Field(default_factory=list, description="核心理由不少于3条")
    confidence: int = Field(ge=0, le=100)
    suggested_entry_low: Optional[float] = None
    suggested_entry_high: Optional[float] = None
    risk_points: Optional[list[str]] = None
    analyst_consensus: list[str] = Field(default_factory=list)
    debate_verdict: str = ""
    composite_score: int = Field(default=0, ge=-100, le=100)


class AnalysisReport(BaseModel):
    """一次完整分析的输出报告"""
    generated_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    stocks_analyzed: int
    market_overview: str = ""
    sentiment_summary: str = ""
    policy_impact: str = ""

    bullish: list[AStockRecommendation] = Field(default_factory=list)
    cautious: list[AStockRecommendation] = Field(default_factory=list)
    bearish: list[AStockRecommendation] = Field(default_factory=list)

    # 各分析师对每个标的的观点矩阵
    analyst_opinions: dict[str, list[AnalystOpinion]] = Field(default_factory=dict)
    # 辩论记录
    debate_records: dict[str, DebateRecord] = Field(default_factory=dict)
