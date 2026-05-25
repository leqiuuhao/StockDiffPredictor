"""
A股分析模块 — 数据适配层

参考 TradingAgents 的分层数据获取设计，
优先使用 akshare（免费），tushare 作为可选的补充数据源。
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta
from typing import Optional

from .config import DATA_CONFIG, A_SHARE_SPECIFICS
from .schemas import (
    QuoteData, FinanceData, MoneyFlowData,
    SentimentData, NewsItem, StockBundle,
)

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════
# A. 实时行情
# ═══════════════════════════════════════════════════════════════

def _patch_akshare():
    """给 akshare 的 requests 加浏览器头，减少被反爬"""
    try:
        import requests
        session = requests.Session()
        session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        })
        import akshare as ak
        if hasattr(ak, '_requests_session'):
            ak._requests_session = session
    except Exception:
        pass


def fetch_quote(symbol: str) -> Optional[QuoteData]:
    """获取实时行情（含涨跌停状态）"""
    try:
        import akshare as ak
        _patch_akshare()
        df = ak.stock_zh_a_spot_em()
        row = df[df['代码'] == symbol]
        if row.empty:
            return None
        r = row.iloc[0]
        price = float(r['最新价'])
        limit_up = float(r['涨停'])
        limit_down = float(r['跌停'])
        return QuoteData(
            symbol=symbol,
            name=str(r['名称']),
            price=price,
            change_pct=float(r['涨跌幅']),
            limit_up=limit_up,
            limit_down=limit_down,
            is_limit_up=abs(price - limit_up) < 0.01,
            is_limit_down=abs(price - limit_down) < 0.01,
            turnover_rate=float(r.get('换手率', 0) or 0),
            volume_ratio=float(r.get('量比', 0) or 0),
            update_time=datetime.now().strftime('%H:%M:%S'),
        )
    except Exception as e:
        logger.warning(f"获取行情失败 {symbol}: {e}")
        return None


def fetch_quotes_batch(symbols: list[str]) -> dict[str, QuoteData]:
    """批量获取实时行情"""
    results = {}
    try:
        import akshare as ak
        df = ak.stock_zh_a_spot_em()
        for symbol in symbols:
            row = df[df['代码'] == symbol]
            if row.empty:
                continue
            r = row.iloc[0]
            price = float(r['最新价'])
            limit_up = float(r['涨停'])
            limit_down = float(r['跌停'])
            results[symbol] = QuoteData(
                symbol=symbol,
                name=str(r['名称']),
                price=price,
                change_pct=float(r['涨跌幅']),
                limit_up=limit_up,
                limit_down=limit_down,
                is_limit_up=abs(price - limit_up) < 0.01,
                is_limit_down=abs(price - limit_down) < 0.01,
                turnover_rate=float(r.get('换手率', 0) or 0),
                volume_ratio=float(r.get('量比', 0) or 0),
                update_time=datetime.now().strftime('%H:%M:%S'),
            )
    except Exception as e:
        logger.warning(f"批量行情获取失败: {e}")
    return results


# ═══════════════════════════════════════════════════════════════
# B. 财务数据
# ═══════════════════════════════════════════════════════════════

def fetch_finance(symbol: str) -> Optional[FinanceData]:
    """获取财务指标（PE/PB/ROE/增速）"""
    try:
        import akshare as ak

        # 个股信息（PE/PB）
        try:
            info = ak.stock_individual_info_em(symbol=symbol)
            info_dict = dict(zip(info['item'], info['value']))
        except Exception:
            info_dict = {}

        pe = _safe_float(info_dict.get('市盈率-动态'))
        pb = _safe_float(info_dict.get('市净率'))

        # 财务指标
        fin = FinanceData(symbol=symbol, pe=pe, pb=pb)

        try:
            fin_df = ak.stock_financial_analysis_indicator(symbol=symbol)
            if not fin_df.empty:
                latest = fin_df.iloc[0]
                fin.roe = _safe_float(latest.get('净资产收益率'))
                fin.revenue_growth = _safe_float(latest.get('营业总收入同比增长率'))
                fin.profit_growth = _safe_float(latest.get('归属母公司净利润同比增长率'))
                fin.debt_ratio = _safe_float(latest.get('资产负债率'))
        except Exception:
            logger.debug(f"财务指标获取失败 {symbol}")

        return fin
    except Exception as e:
        logger.warning(f"获取财务数据失败 {symbol}: {e}")
        return FinanceData(symbol=symbol)


def fetch_finance_batch(symbols: list[str]) -> dict[str, FinanceData]:
    results = {}
    for s in symbols:
        f = fetch_finance(s)
        if f:
            results[s] = f
    return results


# ═══════════════════════════════════════════════════════════════
# C. 资金流向
# ═══════════════════════════════════════════════════════════════

def fetch_money_flow(symbol: str) -> Optional[MoneyFlowData]:
    """获取个股资金流向（主力净流入/流出）"""
    try:
        import akshare as ak
        flow = MoneyFlowData(symbol=symbol)

        # 个股资金流向
        try:
            df = ak.stock_individual_fund_flow(stock=symbol, market="sz" if symbol.startswith(('0', '3', '2')) else "sh")
            if not df.empty:
                latest = df.iloc[-1]
                flow.main_net_inflow = _safe_float(latest.get('主力净流入', 0))
                recent_5d = df.tail(5)['主力净流入'].sum() if '主力净流入' in df.columns else 0
                recent_20d = df.tail(20)['主力净流入'].sum() if '主力净流入' in df.columns else 0
                flow.main_net_inflow_5d = float(recent_5d)
                flow.main_net_inflow_20d = float(recent_20d)
        except Exception:
            pass

        return flow
    except Exception as e:
        logger.warning(f"获取资金流向失败 {symbol}: {e}")
        return MoneyFlowData(symbol=symbol)


# ═══════════════════════════════════════════════════════════════
# D. A股市场情绪
# ═══════════════════════════════════════════════════════════════

def fetch_market_sentiment() -> Optional[SentimentData]:
    """获取A股整体市场情绪指标（含指数涨跌+涨跌家数）"""
    try:
        import akshare as ak
        sent = SentimentData()

        # 涨停跌停统计（限时5秒）
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as ex:
            fut_spot = ex.submit(ak.stock_zh_a_spot_em)
            try:
                spot = fut_spot.result(timeout=8)
                sent.limit_up_count = int((spot['涨跌幅'] >= 9.9).sum())
                sent.limit_down_count = int((spot['涨跌幅'] <= -9.9).sum())
                limit_up_stocks = spot[spot['涨跌幅'] >= 9.9]
                if len(limit_up_stocks) > 0:
                    open_count = (limit_up_stocks['最高'] > limit_up_stocks['最新价']).sum()
                    sent.bomb_rate = round(float(open_count) / len(limit_up_stocks) * 100, 1)
            except Exception:
                pass
        return sent
    except Exception as e:
        logger.warning(f"获取市场情绪失败: {e}")
        return None


# ═══════════════════════════════════════════════════════════════
# E. 新闻与公告
# ═══════════════════════════════════════════════════════════════

def fetch_stock_news(symbol: str, limit: int = 10) -> list[NewsItem]:
    """获取个股相关新闻"""
    items = []
    try:
        import akshare as ak
        df = ak.stock_news_em(symbol=symbol)
        if df is not None and not df.empty:
            for _, row in df.head(limit).iterrows():
                title = str(row.get('标题', row.get('title', '')))
                items.append(NewsItem(
                    title=title,
                    source='东方财富',
                    time=str(row.get('发布时间', '')),
                    category="公司",
                    impact="一般",
                    sentiment="中性",
                ))
    except Exception:
        pass
    return items


def fetch_policy_news(limit: int = 20) -> list[NewsItem]:
    """获取宏观/政策类新闻"""
    items = []
    try:
        import akshare as ak
        # 财联社电报
        try:
            df = ak.stock_info_global_cls()
            if df is not None and not df.empty:
                for _, row in df.head(limit).iterrows():
                    title = str(row.get('标题', ''))
                    items.append(NewsItem(
                        title=title,
                        source='财联社',
                        time=str(row.get('发布时间', '')),
                        category="政策",
                        impact="一般",
                        sentiment="中性",
                    ))
        except Exception:
            pass
    except Exception as e:
        logger.warning(f"政策新闻获取失败: {e}")
    return items


# ═══════════════════════════════════════════════════════════════
# F. 完整数据打包
# ═══════════════════════════════════════════════════════════════

def fetch_stock_bundle(symbol: str, include_news: bool = True) -> StockBundle:
    """拉取单支持股票的全部数据，打包为 StockBundle"""
    quote = fetch_quote(symbol)
    name = quote.name if quote else symbol

    bundle = StockBundle(
        symbol=symbol,
        name=name,
        quote=quote,
        finance=fetch_finance(symbol),
        money_flow=fetch_money_flow(symbol),
        market_sentiment=fetch_market_sentiment(),
    )

    if include_news:
        bundle.related_news = fetch_stock_news(symbol)

    return bundle


def fetch_stock_bundles(symbols: list[str]) -> dict[str, StockBundle]:
    """批量拉取，共享市场情绪数据"""
    sentiment = fetch_market_sentiment()
    quotes = fetch_quotes_batch(symbols)

    bundles = {}
    for symbol in symbols:
        quote = quotes.get(symbol)
        name = quote.name if quote else symbol
        bundles[symbol] = StockBundle(
            symbol=symbol,
            name=name,
            quote=quote,
            finance=fetch_finance(symbol),
            money_flow=fetch_money_flow(symbol),
            market_sentiment=sentiment,
        )
    return bundles


def _safe_float(val) -> Optional[float]:
    if val is None or val == '' or val == '-':
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None
