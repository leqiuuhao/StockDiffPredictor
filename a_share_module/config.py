"""
A股分析模块 — 配置中心
"""

import os

# ── 数据源配置 ───────────────────────────────────────────────

DATA_CONFIG = {
    "tushare_token": os.getenv("TUSHARE_TOKEN", ""),
    "use_akshare": True,           # 优先使用 akshare（免费）
    "use_tushare": False,          # 有 token 才启用
    "cache_expire_hours": 4,
    "request_timeout": 15,
}

# ── 分析师权重 ───────────────────────────────────────────────

ANALYST_WEIGHTS = {
    "fundamental": 0.30,     # 基本面
    "sentiment":  0.25,      # 舆情
    "news_policy": 0.25,     # 新闻政策
    "technical":  0.20,      # 技术面
}

# ── 评分阈值 ────────────────────────────────────────────────

SCORE_THRESHOLDS = {
    "bullish": 35,           # >= 35 看好
    "cautious": -10,         # -10 ~ 34 谨慎持有
    "bearish_threshold": -10,  # < -10 不推荐
}

# ── A股特色参数 ──────────────────────────────────────────────

A_SHARE_SPECIFICS = {
    "limit_up_threshold": 9.9,       # 主板涨停幅度（科创/创业板按20%）
    "pe_percentile_years": 10,       # PE分位数回溯年数
    "northbound_threshold": 0.05,    # 北向持仓>=5%视为重仓
    "pledge_ratio_warning": 30.0,    # 质押比例>=30%警告
    "goodwill_ratio_warning": 30.0,  # 商誉占比>=30%警告
    "debt_ratio_warning": 70.0,      # 资产负债率>=70%警告
}

# ── 关注的指数 ───────────────────────────────────────────────

WATCH_INDICES = {
    "sh000001": "上证指数",
    "sz399001": "深证成指",
    "sz399006": "创业板指",
    "sh000688": "科创50",
    "sh000300": "沪深300",
}

# ── 政策关键词 ───────────────────────────────────────────────

POLICY_KEYWORDS = {
    "重大": ["政治局会议", "国务院常务会议", "中央经济工作会议", "国常会", "证监会主席",
             "央行降准", "央行降息", "LPR下调", "印花税", "IPO暂停", "再融资新政"],
    "行业影响": ["新能源汽车补贴", "光伏", "半导体", "AI", "人工智能", "碳中和", "数字经济",
                "房地产", "城中村改造", "化债", "医药集采", "教培"],
}
