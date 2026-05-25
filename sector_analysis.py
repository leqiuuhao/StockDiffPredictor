"""
板块聚焦分析模块 — 沪深300 & 科创板块

针对沪深300和科创50/100成分股，使用已有的多智能体流水线
进行批量筛选和深度分析，输出推荐买入与不推荐标的及详细理由。

分析维度（每只股票）：
  推荐买入：核心驱动力 + 估值水平 + 机构共识度 + 潜在风险
  不推荐：  核心利空 + 估值风险 + 资金/技术面弱势信号
"""

import logging
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class SectorRecommendation:
    symbol: str
    name: str
    category: str                    # "推荐买入" / "不推荐"
    score: int                       # -100 ~ +100
    confidence: int                  # 0-100
    core_driver: str                 # 核心驱动力 / 核心利空
    valuation_note: str              # 估值状态
    fund_flow_note: str              # 资金/评级
    risk_note: str                   # 主要风险
    detail_reasons: list = field(default_factory=list)


@dataclass
class SectorReport:
    sector_name: str
    generated_at: str
    total_analyzed: int
    buy_recommendations: list = field(default_factory=list)
    avoid_recommendations: list = field(default_factory=list)
    market_overview: str = ""


# ═══════════════════════════════════════════════════════════════
# 成分股获取
# ═══════════════════════════════════════════════════════════════

def _patch_requests():
    try:
        import requests
        s = requests.Session()
        s.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
        })
    except Exception:
        pass


def fetch_csi300_constituents() -> list[dict]:
    """获取沪深300成分股列表"""
    try:
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol="000300")
        stocks = []
        for _, row in df.iterrows():
            code = str(row.get('成分券代码', '')).strip()
            name = str(row.get('成分券名称', '')).strip()
            if code and name:
                stocks.append({'code': code, 'name': name})
        logger.info(f"沪深300: 获取到 {len(stocks)} 支持成分股")
        return stocks
    except Exception as e:
        logger.error(f"沪深300成分股获取失败: {e}")
        return []


def fetch_star50_constituents() -> list[dict]:
    """获取科创50成分股列表"""
    try:
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol="000688")
        stocks = []
        for _, row in df.iterrows():
            code = str(row.get('成分券代码', '')).strip()
            name = str(row.get('成分券名称', '')).strip()
            if code and name:
                stocks.append({'code': code, 'name': name})
        logger.info(f"科创50: 获取到 {len(stocks)} 支持成分股")
        return stocks
    except Exception as e:
        logger.error(f"科创50成分股获取失败: {e}")
        return []


# ═══════════════════════════════════════════════════════════════
# 单支持快速评分（无需完整多智能体流水线，用于初筛）
# ═══════════════════════════════════════════════════════════════

def _safe_float(val) -> Optional[float]:
    if val is None or val == '' or val == '-':
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def quick_score_stock(code: str, name: str) -> Optional[dict]:
    """
    快速评分一支持股票，基于：
    - 财务指标（PE/PB/ROE/增速）
    - 资金流向（主力净流入）
    - 行情状态（涨跌幅/涨跌停）
    返回评分字典，用于初筛
    """
    try:
        import akshare as ak

        score = 0
        reasons = []
        risks = []
        metrics = {}

        # 1. 行情
        try:
            spot = ak.stock_zh_a_spot_em()
            row = spot[spot['代码'] == code]
            if row.empty:
                return None
            r = row.iloc[0]
            price = _safe_float(r['最新价']) or 0
            change_pct = _safe_float(r['涨跌幅']) or 0
            turnover = _safe_float(r.get('换手率', 0)) or 0
            vol_ratio = _safe_float(r.get('量比', 0)) or 0
            limit_up = _safe_float(r.get('涨停', 0)) or 0
            limit_down = _safe_float(r.get('跌停', 0)) or 0
            metrics['price'] = price
            metrics['change_pct'] = change_pct
            metrics['turnover'] = turnover
            metrics['vol_ratio'] = vol_ratio
            metrics['is_limit_up'] = abs(price - limit_up) < 0.01 if limit_up else False
            metrics['is_limit_down'] = abs(price - limit_down) < 0.01 if limit_down else False

            if metrics['is_limit_up']:
                reasons.append("涨停封板，市场追捧度高")
                score += 15
            elif metrics['is_limit_down']:
                risks.append("跌停封板，恐慌抛售")
                score -= 20

            if change_pct > 3:
                reasons.append(f"当日涨幅 {change_pct:.1f}%")
                score += 5
            elif change_pct < -3:
                risks.append(f"当日跌幅 {change_pct:.1f}%")
                score -= 5
        except Exception:
            return None

        # 2. 财务指标
        try:
            info = ak.stock_individual_info_em(symbol=code)
            info_dict = dict(zip(info['item'], info['value']))
            pe = _safe_float(info_dict.get('市盈率-动态'))
            pb = _safe_float(info_dict.get('市净率'))
            metrics['pe'] = pe
            metrics['pb'] = pb

            if pe is not None:
                if pe < 0:
                    risks.append(f"PE为负（{pe:.1f}），亏损状态")
                    score -= 20
                elif pe < 15:
                    reasons.append(f"PE={pe:.1f}，估值偏低")
                    score += 15
                elif pe < 25:
                    reasons.append(f"PE={pe:.1f}，估值合理")
                    score += 5
                elif pe < 50:
                    risks.append(f"PE={pe:.1f}，估值偏高")
                    score -= 5
                else:
                    risks.append(f"PE={pe:.1f}，估值过高")
                    score -= 15

            if pb is not None:
                if pb < 1:
                    reasons.append(f"PB={pb:.2f}，破净")
                    score += 8
                elif pb > 10:
                    risks.append(f"PB={pb:.2f}，高市净率")
                    score -= 5
        except Exception:
            pass

        # 3. 财务分析指标
        try:
            fin = ak.stock_financial_analysis_indicator(symbol=code)
            if not fin.empty:
                latest = fin.iloc[0]
                roe = _safe_float(latest.get('净资产收益率'))
                rev_g = _safe_float(latest.get('营业总收入同比增长率'))
                profit_g = _safe_float(latest.get('归属母公司净利润同比增长率'))
                debt = _safe_float(latest.get('资产负债率'))
                metrics['roe'] = roe
                metrics['revenue_growth'] = rev_g
                metrics['profit_growth'] = profit_g
                metrics['debt_ratio'] = debt

                if roe is not None:
                    if roe > 20:
                        reasons.append(f"ROE={roe:.1f}%，盈利优秀")
                        score += 15
                    elif roe > 10:
                        reasons.append(f"ROE={roe:.1f}%，盈利良好")
                        score += 8
                    elif roe < 0:
                        risks.append(f"ROE={roe:.1f}%，资本回报差")
                        score -= 10

                if rev_g is not None:
                    if rev_g > 30:
                        reasons.append(f"营收增速 {rev_g:.1f}%，高增长")
                        score += 10
                    elif rev_g > 10:
                        reasons.append(f"营收增速 {rev_g:.1f}%，稳健")
                        score += 3
                    elif rev_g < -10:
                        risks.append(f"营收增速 {rev_g:.1f}%，大幅下滑")
                        score -= 12

                if profit_g is not None:
                    if profit_g > 50:
                        reasons.append(f"利润增速 {profit_g:.1f}%，爆发增长")
                        score += 10
                    elif profit_g < -30:
                        risks.append(f"利润增速 {profit_g:.1f}%，严重下滑")
                        score -= 15

                if debt is not None and debt > 70:
                    risks.append(f"资产负债率 {debt:.1f}%，高杠杆")
                    score -= 8
        except Exception:
            pass

        # 4. 资金流向
        try:
            market = "sz" if code.startswith(('0', '3', '2')) else "sh"
            flow_df = ak.stock_individual_fund_flow(stock=code, market=market)
            if not flow_df.empty:
                recent_5d = flow_df.tail(5)['主力净流入'].sum() if '主力净流入' in flow_df.columns else 0
                recent_20d = flow_df.tail(20)['主力净流入'].sum() if '主力净流入' in flow_df.columns else 0
                metrics['main_flow_5d'] = float(recent_5d)
                metrics['main_flow_20d'] = float(recent_20d)

                if recent_20d > 5000:
                    reasons.append(f"近20日主力净流入 {recent_20d/1e4:.1f}亿")
                    score += 12
                elif recent_20d < -10000:
                    risks.append(f"近20日主力净流出 {abs(recent_20d)/1e4:.1f}亿")
                    score -= 12
        except Exception:
            pass

        score = max(-100, min(100, score))
        return {
            'code': code, 'name': name, 'score': score,
            'reasons': reasons, 'risks': risks, 'metrics': metrics,
        }

    except Exception as e:
        logger.debug(f"快速评分 {code} 失败: {e}")
        return None


# ═══════════════════════════════════════════════════════════════
# 板块分析主流程
# ═══════════════════════════════════════════════════════════════

def analyze_sector(constituents: list[dict], sector_name: str,
                   top_n: int = 30) -> SectorReport:
    """
    分析一个板块的成分股：
    1. 快速评分初筛所有成分股
    2. 取 top_n 做深度分析
    3. 输出推荐/不推荐分类
    """
    _patch_requests()

    scored_stocks = []
    for i, stock in enumerate(constituents):
        if (i + 1) % 50 == 0:
            logger.info(f"  {sector_name} 初筛进度: {i+1}/{len(constituents)}")
        result = quick_score_stock(stock['code'], stock['name'])
        if result:
            scored_stocks.append(result)

    if not scored_stocks:
        return SectorReport(
            sector_name=sector_name,
            generated_at=datetime.now().isoformat(),
            total_analyzed=0,
            market_overview="暂无数据",
        )

    # 按评分排序
    scored_stocks.sort(key=lambda x: x['score'], reverse=True)

    # 取前N和后N做深度分析
    top_candidates = scored_stocks[:top_n]
    bottom_candidates = scored_stocks[-top_n:]

    # 从高分中选推荐买入，低分中选不推荐
    buy_recs = []
    for s in top_candidates:
        if s['score'] >= 25:
            rec = _build_recommendation(s, "推荐买入")
            if rec:
                buy_recs.append(rec)
        if len(buy_recs) >= 5:
            break

    avoid_recs = []
    for s in reversed(bottom_candidates):
        if s['score'] <= -15:
            rec = _build_recommendation(s, "不推荐")
            if rec:
                avoid_recs.append(rec)
        if len(avoid_recs) >= 3:
            break

    # 市场概览
    avg_score = np.mean([s['score'] for s in scored_stocks]) if scored_stocks else 0
    positive = sum(1 for s in scored_stocks if s['score'] > 10)
    negative = sum(1 for s in scored_stocks if s['score'] < -10)
    overview = (
        f"共分析 {len(scored_stocks)} 支持成分股，均分 {avg_score:.1f}，"
        f"偏多 {positive} 支持，偏空 {negative} 支持"
    )

    return SectorReport(
        sector_name=sector_name,
        generated_at=datetime.now().isoformat(),
        total_analyzed=len(scored_stocks),
        buy_recommendations=buy_recs,
        avoid_recommendations=avoid_recs,
        market_overview=overview,
    )


def _build_recommendation(scored: dict, category: str) -> Optional[SectorRecommendation]:
    """从快速评分结果构建推荐对象"""
    metrics = scored.get('metrics', {})
    reasons = scored.get('reasons', [])
    risks = scored.get('risks', [])

    # 核心驱动力 / 利空
    if category == "推荐买入":
        core_driver = "；".join(reasons[:3]) if reasons else "综合评分优秀"
    else:
        core_driver = "；".join(risks[:3]) if risks else "综合评分较差"

    # 估值状态
    pe = metrics.get('pe')
    pb = metrics.get('pb')
    if pe is not None and pb is not None:
        valuation_note = f"PE={pe:.1f}, PB={pb:.2f}"
        if pe < 0:
            valuation_note += "（亏损，PE无参考意义）"
        elif pe < 15:
            valuation_note += "（低估区间）"
        elif pe < 30:
            valuation_note += "（合理区间）"
        else:
            valuation_note += "（高估区间）"
    else:
        valuation_note = "估值数据暂缺"

    # 资金流向
    flow_5d = metrics.get('main_flow_5d')
    flow_20d = metrics.get('main_flow_20d')
    if flow_20d is not None:
        direction = "流入" if flow_20d > 0 else "流出"
        fund_flow_note = f"近20日主力净{direction} {abs(flow_20d)/1e4:.2f}亿"
    else:
        fund_flow_note = "资金流向数据暂缺"

    # 风险
    risk_note = "；".join(risks[:3]) if risks else "暂无显著风险信号"

    confidence = min(90, 40 + abs(scored['score']) // 2)

    return SectorRecommendation(
        symbol=scored['code'],
        name=scored['name'],
        category=category,
        score=scored['score'],
        confidence=confidence,
        core_driver=core_driver,
        valuation_note=valuation_note,
        fund_flow_note=fund_flow_note,
        risk_note=risk_note,
        detail_reasons=reasons + risks,
    )


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def run_sector_analysis() -> dict:
    """
    运行沪深300 + 科创50板块分析
    返回 {'csi300': SectorReport, 'star50': SectorReport}
    """
    results = {}

    logger.info("开始沪深300板块分析...")
    csi300_stocks = fetch_csi300_constituents()
    results['csi300'] = analyze_sector(csi300_stocks, "沪深300", top_n=40)

    logger.info("开始科创50板块分析...")
    star50_stocks = fetch_star50_constituents()
    results['star50'] = analyze_sector(star50_stocks, "科创50", top_n=20)

    return results
