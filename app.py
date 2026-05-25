import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
import io
import sys
import time
from datetime import datetime

from core import (
    init_db, get_stock_data, calculate_derivatives,
    generate_signal, save_signal_to_db, get_stock_name,
    get_stock_quote,
    register_user, login_user, change_user_password,
    add_to_watchlist, remove_from_watchlist, get_watchlist, is_in_watchlist,
    save_prediction_to_db, get_predictions,
    search_stocks,
)
from trading_agent import run_multi_agent_analysis
from technical_indicators import run_technical_analysis
from strategy_backtest import run_backtest
from pattern_recognition import run_pattern_recognition
from a_share_module import run_a_share_analysis
from sector_analysis import run_sector_analysis


def render_toast():
    """渲染右上角带动画的提示条（从 session_state 读取）"""
    msg = st.session_state.pop('toast_msg', None)
    kind = st.session_state.pop('toast_kind', 'success')
    if not msg:
        return
    colors = {
        "success": ("#27ae60", "#eafaf1", "✅"),
        "error":   ("#e74c3c", "#fdedec", "❌"),
        "warning": ("#f39c12", "#fef9e7", "⚠️"),
    }
    border, bg, icon = colors.get(kind, colors["success"])
    st.markdown(f"""
    <style>
    @keyframes toastSlideIn {{
        from {{ transform: translateX(120%); opacity: 0; }}
        to   {{ transform: translateX(0);    opacity: 1; }}
    }}
    @keyframes toastSlideOut {{
        from {{ transform: translateX(0);    opacity: 1; }}
        to   {{ transform: translateX(120%); opacity: 0; }}
    }}
    .toast-notify {{
        position: fixed; top: 20px; right: 20px; z-index: 9999;
        background: {bg}; border-left: 5px solid {border};
        border-radius: 10px; padding: 14px 22px;
        box-shadow: 0 6px 24px rgba(0,0,0,0.15);
        font-size: 0.95rem; font-weight: 600; color: #2c3e50;
        animation: toastSlideIn 0.35s ease-out forwards;
        display: flex; align-items: center; gap: 10px;
        max-width: 360px;
    }}
    .toast-notify.closing {{
        animation: toastSlideOut 0.3s ease-in forwards;
    }}
    </style>
    <div class="toast-notify" id="toast-box">
        <span style="font-size:1.2rem;">{icon}</span>
        <span>{msg}</span>
    </div>
    <script>
    (function() {{
        var el = document.getElementById('toast-box');
        if (!el) return;
        setTimeout(function() {{
            el.classList.add('closing');
            setTimeout(function() {{ if (el.parentNode) el.parentNode.removeChild(el); }}, 300);
        }}, 2200);
    }})();
    </script>
    """, unsafe_allow_html=True)


def notify(message: str, kind: str = "success"):
    """将提示消息写入 session_state，rerun 后由 render_toast() 渲染"""
    st.session_state.toast_msg = message
    st.session_state.toast_kind = kind

_log_capture = io.StringIO()
_log_handler = logging.StreamHandler(_log_capture)
_log_handler.setLevel(logging.INFO)
_log_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
logging.getLogger().addHandler(_log_handler)


def _fmt_date(date_str: str) -> str:
    try:
        dt = pd.to_datetime(date_str)
        return f"{dt.year}年{dt.month}月{dt.day}日"
    except Exception:
        return date_str


def _get_captured_logs() -> str:
    return _log_capture.getvalue()


def _clear_captured_logs():
    _log_capture.truncate(0)
    _log_capture.seek(0)


# ── 1. 关键指标行 ────────────────────────────────────────────

def display_key_metrics(df: pd.DataFrame):
    """顶部指标卡片：最新价、涨跌、成交量、振幅"""
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest

    price = latest['close']
    prev_price = prev['close']
    change = price - prev_price
    change_pct = (change / prev_price * 100) if prev_price else 0
    volume = latest.get('volume', 0)
    high = df['high'].tail(20).max()
    low = df['low'].tail(20).min()
    amplitude = (high - low) / low * 100 if low else 0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("最新价", f"{price:.2f}", delta=f"{change:+.2f} ({change_pct:+.2f}%)")
    c2.metric("最高 (20日)", f"{high:.2f}")
    c3.metric("最低 (20日)", f"{low:.2f}")
    c4.metric("成交量", f"{volume / 1e4:.0f}万" if volume > 1e4 else f"{volume:.0f}")
    c5.metric("振幅 (20日)", f"{amplitude:.2f}%")


# ── 2. 导数解读卡片 ──────────────────────────────────────────

def display_derivative_explanation(signal_info: dict):
    """自然语言解释 d1/d2/d3 的含义"""
    d1 = signal_info.get('d1', 0)
    d2 = signal_info.get('d2', 0)
    d3 = signal_info.get('d3', 0)

    eps = 0.005

    def _trend(v, name):
        if v > eps:
            return f"**{name} > 0**：价格上涨，处于上升趋势中"
        elif v < -eps:
            return f"**{name} < 0**：价格下跌，处于下降趋势中"
        else:
            return f"**{name} ≈ 0**：价格横盘，方向不明确"

    def _accel(v, name):
        if v > eps:
            return f"**{name} > 0**：趋势正在加速（向好）"
        elif v < -eps:
            return f"**{name} < 0**：趋势正在减速（动能衰减）"
        else:
            return f"**{name} ≈ 0**：趋势匀速，暂无拐点迹象"

    def _jerk(v, name):
        if v > eps:
            return f"**{name} > 0**：加速度在增大，动能正在积累"
        elif v < -eps:
            return f"**{name} < 0**：加速度在减小，动能正在衰竭"
        else:
            return f"**{name} ≈ 0**：加速度稳定，动能无明显变化"

    lines = [
        f"📐 {_trend(d1, 'd1（一阶导 / 速度）')}",
        f"⚡ {_accel(d2, 'd2（二阶导 / 加速度）')}",
        f"🔥 {_jerk(d3, 'd3（三阶导 / 加加速度）')}",
    ]

    st.markdown(f"""
    <div style="background:#f8f9fa;border-radius:12px;padding:20px;margin:12px 0;
                border:1px solid #dee2e6;font-size:0.95rem;line-height:2;">
        {"<br>".join(lines)}
    </div>
    """, unsafe_allow_html=True)


# ── 3+4. K线图 + 拐点标注 ────────────────────────────────────

def plot_dashboard(df: pd.DataFrame, df_result: pd.DataFrame,
                   signal_info: dict, code: str = "", name: str = ""):
    dates = pd.to_datetime(df_result['date'])

    # 图表标题
    label = f"{name}（{code}）" if name and name != code else code
    title_text = f"{label} — {signal_info.get('signal', '')}"

    # 对齐行数
    n = min(len(df), len(df_result))
    df_aligned = df.tail(n).reset_index(drop=True)
    df_res_aligned = df_result.tail(n).reset_index(drop=True)
    dates_dt = pd.to_datetime(df_res_aligned['date'])
    dates_cn = [_fmt_date(d) for d in df_res_aligned['date']]

    # 均线
    ma5 = df_aligned['close'].rolling(5).mean()
    ma10 = df_aligned['close'].rolling(10).mean()
    ma20 = df_aligned['close'].rolling(20).mean()

    # d1 穿 0 点
    d1_vals = df_res_aligned['d1'].values
    crossover_idx = []
    crossover_dates = []
    crossover_prices = []
    for i in range(1, len(d1_vals)):
        if (d1_vals[i] > 0 and d1_vals[i-1] < 0) or (d1_vals[i] < 0 and d1_vals[i-1] > 0):
            crossover_idx.append(i)
            crossover_dates.append(dates_cn[i])
            crossover_prices.append(df_res_aligned['price_smooth'].iloc[i])

    has_top_div = '顶背离' in signal_info.get('strength', '')
    has_bottom_div = '底背离' in signal_info.get('strength', '')

    # hover 模板
    hover_date = '%{x|%m月%d日}'
    kline_hovertemplate = (
        f'<b>{label}</b><br>'
        '日期: %{x|%Y年%m月%d日}<br>'
        '开盘: %{open:.2f}<br>'
        '最高: %{high:.2f}<br>'
        '最低: %{low:.2f}<br>'
        '收盘: %{close:.2f}<extra></extra>'
    )
    ma_hovertemplate = (
        f'<b>{label}</b><br>'
        '日期: %{x|%Y年%m月%d日}<br>'
        '%{y:.2f}<extra>%{data.name}</extra>'
    )

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True,
        subplot_titles=('K线 + 均线（MA5/MA10/MA20）', '一阶导数 d1（红涨绿跌）',
                        '二阶导数 d2', '三阶导数 d3'),
        vertical_spacing=0.06,
        row_heights=[0.35, 0.22, 0.22, 0.21]
    )

    # ── Row 1 ──
    fig.add_trace(
        go.Candlestick(x=dates_dt, open=df_aligned['open'], high=df_aligned['high'],
                       low=df_aligned['low'], close=df_aligned['close'],
                       name='K线', increasing_line_color='#e74c3c',
                       decreasing_line_color='#2ecc71',
                       hovertemplate=kline_hovertemplate,
                       legendgroup='price'),
        row=1, col=1
    )
    for ma, ma_name, ma_color in [(ma5, 'MA5', '#f39c12'), (ma10, 'MA10', '#3498db'),
                                    (ma20, 'MA20', '#9b59b6')]:
        fig.add_trace(
            go.Scatter(x=dates_dt, y=ma, mode='lines', name=ma_name,
                       line=dict(color=ma_color, width=1),
                       hovertemplate=ma_hovertemplate,
                       legendgroup='ma'),
            row=1, col=1
        )
    fig.add_trace(
        go.Scatter(x=dates_dt, y=df_res_aligned['price_smooth'], mode='lines',
                   name='平滑价', line=dict(color='#000', width=2),
                   hovertemplate=(
                       f'<b>{label}</b><br>'
                       '日期: %{x|%Y年%m月%d日}<br>'
                       '平滑价: %{y:.2f}<extra></extra>'
                   ),
                   legendgroup='smooth'),
        row=1, col=1
    )
    if crossover_idx:
        fig.add_trace(
            go.Scatter(x=dates_dt.iloc[crossover_idx],
                       y=df_res_aligned['price_smooth'].iloc[crossover_idx],
                       mode='markers', name='d1穿0',
                       marker=dict(symbol='diamond', size=10, color='#e74c3c',
                                   line=dict(width=1, color='#fff')),
                       hovertemplate=(
                           f'<b>{label}</b><br>'
                           '日期: %{x|%Y年%m月%d日}<br>'
                           '⚠️ d1 穿越零点（趋势反转信号）<br>'
                           '价格: %{y:.2f}<extra></extra>'
                       ),
                       legendgroup='cross'),
            row=1, col=1
        )

    if has_top_div:
        recent_dt = dates_dt.tail(10)
        recent_price = df_res_aligned['price_smooth'].tail(10)
        fig.add_trace(
            go.Scatter(x=recent_dt, y=recent_price, mode='markers',
                       name='顶背离', marker=dict(symbol='triangle-down', size=12,
                       color='#e74c3c', line=dict(width=1, color='#fff')),
                       hovertemplate=(
                           f'<b>{label}</b><br>'
                           '日期: %{x|%Y年%m月%d日}<br>'
                           '🔴 顶背离警告<br>'
                           '价格: %{y:.2f}<extra></extra>'
                       ),
                       legendgroup='div'),
            row=1, col=1
        )
    if has_bottom_div:
        recent_dt = dates_dt.tail(10)
        recent_price = df_res_aligned['price_smooth'].tail(10)
        fig.add_trace(
            go.Scatter(x=recent_dt, y=recent_price, mode='markers',
                       name='底背离', marker=dict(symbol='triangle-up', size=12,
                       color='#2ecc71', line=dict(width=1, color='#fff')),
                       hovertemplate=(
                           f'<b>{label}</b><br>'
                           '日期: %{x|%Y年%m月%d日}<br>'
                           '🟢 底背离信号<br>'
                           '价格: %{y:.2f}<extra></extra>'
                       ),
                       legendgroup='div'),
            row=1, col=1
        )

    # ── Rows 2/3/4: d1/d2/d3 ──
    deriv_configs = [
        ('d1', '一阶导数（速度）', df_res_aligned['d1']),
        ('d2', '二阶导数（加速度）', df_res_aligned['d2']),
        ('d3', '三阶导数（加加速度）', df_res_aligned['d3']),
    ]
    for row_idx, (col_name, label_cn, series) in enumerate(deriv_configs, start=2):
        vals = series.values
        colors = ['#e74c3c' if v >= 0 else '#2ecc71' for v in vals]
        fig.add_trace(
            go.Bar(x=dates_dt, y=vals, name=col_name,
                   marker_color=colors,
                   hovertemplate=(
                       f'<b>{label}</b><br>'
                       '日期: %{x|%Y年%m月%d日}<br>'
                       f'{label_cn}: %{{y:.4f}}'
                       '<extra></extra>'
                   ),
                   legendgroup=col_name),
            row=row_idx, col=1
        )
        fig.add_hline(y=0, line_dash="dot", line_color="#888", row=row_idx, col=1)

    fig.update_layout(
        height=900,
        title_text=title_text,
        hovermode='x unified',
        showlegend=False,
        margin=dict(l=20, r=20, t=50, b=20),
        template='plotly_white',
        xaxis_rangeslider_visible=False,
    )
    for r in range(1, 5):
        fig.update_xaxes(showgrid=True, gridwidth=0.5, gridcolor='#e0e0e0',
                         tickformat='%m月%d日', row=r, col=1)
    fig.update_yaxes(showgrid=True, gridwidth=0.5, gridcolor='#e0e0e0')

    return fig


# ── 5. 近期表现摘要 ──────────────────────────────────────────

def display_performance_summary(df: pd.DataFrame):
    """近期涨跌幅、最高最低、波动率"""
    closes = df['close']
    n = len(closes)
    if n < 2:
        return

    def _ret(period):
        if n > period:
            return (closes.iloc[-1] / closes.iloc[-1 - period] - 1) * 100
        return None

    ret_1d = _ret(1)
    ret_5d = _ret(5)
    ret_10d = _ret(10)
    ret_20d = _ret(20)

    vol_20d = closes.pct_change().tail(20).std() * 100 if n >= 20 else None

    c1, c2, c3, c4 = st.columns(4)
    for col, period, val in [(c1, "1日", ret_1d), (c2, "5日", ret_5d),
                               (c3, "10日", ret_10d), (c4, "20日", ret_20d)]:
        if val is not None:
            col.metric(f"{period}涨跌幅", f"{val:+.2f}%",
                       delta=f"{'🟢' if val >= 0 else '🔴'}")
        else:
            col.metric(f"{period}涨跌幅", "—")

    c5, c6, c7, c8 = st.columns(4)
    recent_20 = closes.tail(20)
    c5.metric("20日最高", f"{recent_20.max():.2f}")
    c6.metric("20日最低", f"{recent_20.min():.2f}")
    c7.metric("区间涨幅", f"{((recent_20.iloc[-1] / recent_20.iloc[0] - 1) * 100):+.2f}%")
    c8.metric("波动率 (20日)", f"{vol_20d:.2f}%" if vol_20d else "—")


# ── 实时行情卡片 ─────────────────────────────────────────────

def display_quote_card(quote: dict):
    """显示实时行情数据表格"""
    if not quote:
        return

    def _color(v: str) -> str:
        if v and v.startswith('-'):
            return '#2ecc71'
        return '#e74c3c'

    change = quote.get('change', '') or ''
    change_pct = quote.get('change_pct', '') or ''
    change_sign = '+' if change and not change.startswith('-') else ''
    update_time = datetime.now().strftime('%H:%M:%S')

    rows = [
        ('今开', quote.get('open', '-'), '昨收', quote.get('prev_close', '-')),
        ('最高', quote.get('high', '-'), '最低', quote.get('low', '-')),
        ('涨停', f"<span style='color:#e74c3c'>{quote.get('limit_up', '-')}</span>",
         '跌停', f"<span style='color:#2ecc71'>{quote.get('limit_down', '-')}</span>"),
        ('均价', quote.get('avg_price', '-'), '振幅', f"{quote.get('amplitude', '-')}%"),
        ('成交量', quote.get('volume', '-'), '成交额', quote.get('amount', '-')),
        ('量比', quote.get('volume_ratio', '-'), '换手率', f"{quote.get('turnover', '-')}%"),
        ('市盈率(动)', quote.get('pe_dynamic', '-'), '市盈率(静)', quote.get('pe_static', '-')),
        ('市盈率TTM', quote.get('pe_ttm', '-'), '总市值', quote.get('total_mcap', '-')),
        ('流通市值', quote.get('circulating_mcap', '-'), '—', ''),
    ]

    price = quote.get('price', '-')
    name = quote.get('name', '')
    name_html = f'<span style="font-size:0.9rem;color:#555;font-weight:400;">{name}</span>' if name else ''

    html = f"""
    <div style="background:#f8f9fa;border-radius:12px;padding:12px 20px;margin:12px 0;
                border:1px solid #dee2e6;">
        {f'<div style="margin-bottom:6px;">{name_html}</div>' if name else ''}
        <div style="display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:8px;">
            <span style="font-size:0.8rem;color:#888;">最新价</span>
            <span style="font-size:1.6rem;font-weight:900;color:{_color(change)};">
                {price}</span>
            <span style="font-size:0.8rem;color:#888;">涨跌</span>
            <span style="font-size:1rem;font-weight:600;color:{_color(change)};">
                {change_sign}{change}</span>
            <span style="font-size:0.8rem;color:#888;">涨跌幅</span>
            <span style="font-size:1rem;font-weight:600;color:{_color(change)};">
                {change_sign}{change_pct}%</span>
            <span style="font-size:0.75rem;color:#aaa;margin-left:auto;">更新于 {update_time}</span>
        </div>
        <table style="width:100%;font-size:0.88rem;color:#444;border-collapse:collapse;">
    """
    for left_label, left_val, right_label, right_val in rows:
        html += f"""<tr>
            <td style="padding:3px 8px;color:#888;width:10%;white-space:nowrap;">{left_label}</td>
            <td style="padding:3px 8px;width:23%;">{left_val}</td>
            <td style="padding:3px 8px;color:#888;width:10%;white-space:nowrap;">{right_label}</td>
            <td style="padding:3px 8px;width:23%;">{right_val}</td>
        </tr>"""
    html += "</table></div>"
    st.markdown(html, unsafe_allow_html=True)


# ── 信号卡片 ─────────────────────────────────────────────────

def display_signal_card(signal_info: dict, code: str = "", name: str = ""):
    signal = signal_info.get('signal', '观望')
    color_map = {'买入': '#27ae60', '卖出': '#e74c3c', '持有': '#f39c12', '观望': '#95a5a6'}
    bg_map = {'买入': '#eafaf1', '卖出': '#fdedec', '持有': '#fef9e7', '观望': '#ebedef'}
    color = color_map.get(signal, '#95a5a6')
    bg = bg_map.get(signal, '#ebedef')

    title_html = ""
    if name and name != code:
        title_html = f'<span style="font-size:1.4rem;font-weight:700;color:#2c3e50;">{name}（{code}）</span>'
    elif code:
        title_html = f'<span style="font-size:1.4rem;font-weight:700;color:#2c3e50;">{code}</span>'

    st.markdown(f"""
    <div style="background:{bg};border-radius:16px;padding:28px;margin:16px 0;
                border-left:6px solid {color};box-shadow:0 2px 12px rgba(0,0,0,0.06);">
        {f'<div style="margin-bottom:12px;">{title_html}</div>' if title_html else ''}
        <div style="display:flex;align-items:center;gap:16px;flex-wrap:wrap;">
            <div style="font-size:3rem;font-weight:900;color:{color};">{signal}</div>
            <div style="flex:1;">
                <p style="font-size:1.1rem;color:#2c3e50;margin:4px 0;">
                    <strong>趋势：</strong>{signal_info.get('strength', '')}
                </p>
                <p style="font-size:1.1rem;color:#2c3e50;margin:4px 0;">
                    <strong>建议：</strong>{signal_info.get('action', '')}
                </p>
            </div>
        </div>
        <div style="display:flex;gap:24px;margin-top:16px;flex-wrap:wrap;
                    font-size:0.95rem;color:#555;">
            <span><strong>日期：</strong>{_fmt_date(signal_info.get('date', ''))}</span>
            <span><strong>收盘价：</strong>{signal_info.get('close', '')}</span>
            <span><strong>d1：</strong>{signal_info.get('d1', '')}</span>
            <span><strong>d2：</strong>{signal_info.get('d2', '')}</span>
            <span><strong>d3：</strong>{signal_info.get('d3', '')}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ── 主入口 ───────────────────────────────────────────────────

def display_multi_agent_report(report):
    """渲染多智能体分析报告"""
    if report is None:
        st.error("多智能体分析失败，请稍后重试")
        return

    st.markdown("---")
    st.markdown("## 🤖 多智能体交易分析报告")

    # 最终决策卡片
    rec = report.recommendation
    rec_color = {'强烈买入': '#27ae60', '买入': '#2ecc71', '持有': '#f39c12',
                 '卖出': '#e67e22', '强烈卖出': '#e74c3c'}
    rec_bg = {'强烈买入': '#eafaf1', '买入': '#eafaf1', '持有': '#fef9e7',
              '卖出': '#fdedec', '强烈卖出': '#fdedec'}
    color = rec_color.get(rec, '#95a5a6')
    bg = rec_bg.get(rec, '#ebedef')

    col_final1, col_final2, col_final3, col_final4 = st.columns(4)
    with col_final1:
        st.markdown(f"""
        <div style="background:{bg};border-radius:12px;padding:16px;text-align:center;
                    border-left:4px solid {color};height:100%;">
            <div style="font-size:0.8rem;color:#888;">最终建议</div>
            <div style="font-size:1.8rem;font-weight:900;color:{color};">{rec}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_final2:
        st.markdown(f"""
        <div style="background:#f8f9fa;border-radius:12px;padding:16px;text-align:center;
                    border:1px solid #dee2e6;height:100%;">
            <div style="font-size:0.8rem;color:#888;">置信度</div>
            <div style="font-size:1.8rem;font-weight:900;color:#2c3e50;">{report.confidence}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col_final3:
        risk_color = {'低': '#27ae60', '中': '#f39c12', '高': '#e74c3c'}
        rcolor = risk_color.get(report.risk_level, '#95a5a6')
        st.markdown(f"""
        <div style="background:#f8f9fa;border-radius:12px;padding:16px;text-align:center;
                    border:1px solid #dee2e6;height:100%;">
            <div style="font-size:0.8rem;color:#888;">风险等级</div>
            <div style="font-size:1.8rem;font-weight:900;color:{rcolor};">{report.risk_level}</div>
        </div>
        """, unsafe_allow_html=True)
    with col_final4:
        st.markdown(f"""
        <div style="background:#f8f9fa;border-radius:12px;padding:16px;text-align:center;
                    border:1px solid #dee2e6;height:100%;">
            <div style="font-size:0.8rem;color:#888;">仓位建议</div>
            <div style="font-size:0.95rem;font-weight:700;color:#2c3e50;padding-top:8px;">{report.position_suggestion}</div>
        </div>
        """, unsafe_allow_html=True)

    # 多空力量对比
    st.markdown("### ⚔️ 多空辩论")
    bull_pct = report.bull_score / (report.bull_score + report.bear_score) * 100 if (report.bull_score + report.bear_score) > 0 else 50
    st.markdown(f"""
    <div style="background:#f8f9fa;border-radius:12px;padding:16px;margin:8px 0;border:1px solid #dee2e6;">
        <p style="color:#555;margin-bottom:8px;">{report.debate_summary}</p>
        <div style="display:flex;align-items:center;gap:10px;">
            <span style="color:#e74c3c;font-weight:700;width:60px;">空头 {report.bear_score}</span>
            <div style="flex:1;height:20px;background:linear-gradient(to right, #e74c3c, #f39c12 {50-bull_pct/2:.0f}%, #2ecc71);border-radius:10px;"></div>
            <span style="color:#2ecc71;font-weight:700;width:60px;text-align:right;">多头 {report.bull_score}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 各 Agent 详细报告（可折叠）
    st.markdown("### 📊 各智能体分析详情")

    role_icons = {
        'TechnicalAnalyst': '📐', 'SentimentAnalyst': '💡', 'TrendAnalyst': '📈',
        'BullResearcher': '🐂', 'BearResearcher': '🐻', 'Trader': '🎯', 'RiskManager': '🛡️',
    }

    for i, r in enumerate(report.agent_reports):
        icon = role_icons.get(r.agent, '🤖')
        score_color = '#27ae60' if r.score > 0 else '#e74c3c' if r.score < 0 else '#95a5a6'

        with st.expander(f"{icon} {r.role} — {r.summary}", expanded=True):
            col_score, col_conf = st.columns(2)
            with col_score:
                st.markdown(f"**得分:** <span style='color:{score_color};font-size:1.2rem;font-weight:700;'>{r.score:+d}</span>", unsafe_allow_html=True)
            with col_conf:
                st.markdown(f"**置信度:** {r.confidence}%")

            if r.key_metrics:
                st.caption(" | ".join(f"**{k}**: {v}" for k, v in r.key_metrics.items()))

            if r.details:
                for d in r.details:
                    if '分）' in d:
                        st.markdown(f"- {d}")
                    else:
                        st.markdown(f"- {d}")

    # 注意事项
    if report.caveats:
        st.markdown("### ⚠️ 注意事项")
        for c in report.caveats:
            st.warning(c)

    st.caption(f"报告生成时间: {report.timestamp} | 股票: {report.name}（{report.code}）")


def display_technical_report(report):
    """渲染技术指标分析报告"""
    if report is None:
        return
    st.markdown("---")
    st.markdown("## 📊 技术指标分析")
    st.caption(f"综合评分: {report.composite_score:+d} | {report.summary}")

    # 综合评分条
    score = report.composite_score
    bar_color = '#27ae60' if score > 0 else '#e74c3c' if score < 0 else '#95a5a6'
    bar_pos = min(100, max(0, (score + 100) / 2))
    st.markdown(f"""
    <div style="background:#f0f0f0;border-radius:10px;height:24px;margin:8px 0;overflow:hidden;">
        <div style="width:{bar_pos}%;height:100%;background:{bar_color};border-radius:10px;
                    transition:width 0.5s;"></div>
    </div>
    <div style="display:flex;justify-content:space-between;font-size:0.8rem;color:#888;">
        <span>强烈卖出 (-100)</span><span>中性 (0)</span><span>强烈买入 (+100)</span>
    </div>
    """, unsafe_allow_html=True)

    # 各指标结果
    cols = st.columns(3)
    for i, ind in enumerate(report.indicators):
        with cols[i % 3]:
            sig_color = '#27ae60' if ind.signal == '买入' else '#e74c3c' if ind.signal == '卖出' else '#95a5a6'
            st.markdown(f"""
            <div style="background:#f8f9fa;border-radius:10px;padding:12px;margin:4px 0;
                        border:1px solid #dee2e6;">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong>{ind.name}</strong>
                    <span style="color:{sig_color};font-weight:700;">{ind.signal} ({ind.score:+d})</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
            for d in ind.details:
                st.caption(f"• {d}")

    # 信号汇总
    bc1, bc2, bc3 = st.columns(3)
    with bc1:
        st.metric("买入信号", f"{report.buy_signals}/6")
    with bc2:
        st.metric("卖出信号", f"{report.sell_signals}/6")
    with bc3:
        st.metric("综合评分", f"{report.composite_score:+d}")


def display_backtest_report(report):
    """渲染策略回测报告"""
    if report is None:
        st.warning("回测数据不足（需要至少60个交易日）")
        return
    st.markdown("---")
    st.markdown("## 📈 策略回测报告")
    st.caption(f"策略: {report.strategy_name} | {report.start_date} ~ {report.end_date} | 共 {report.total_days} 个交易日")

    # 核心指标卡片
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        delta_color = "normal" if report.total_return >= 0 else "inverse"
        st.metric("总收益率", f"{report.total_return:+.2f}%", delta=f"¥{report.final_equity:,.0f}")
    with c2:
        st.metric("年化收益", f"{report.annual_return:+.2f}%")
    with c3:
        sr_color = "normal" if report.sharpe_ratio >= 1 else "off"
        st.metric("夏普比率", f"{report.sharpe_ratio:.2f}")
    with c4:
        st.metric("最大回撤", f"{report.max_drawdown:.2f}%", delta=f"{report.max_drawdown_days}天")
    with c5:
        st.metric("胜率", f"{report.win_rate:.1f}%", delta=f"{report.winning_trades}/{report.total_trades}")
    with c6:
        st.metric("盈亏比", f"{report.profit_factor:.2f}")

    # 第二行指标
    c7, c8, c9, c10 = st.columns(4)
    with c7:
        st.metric("总交易", report.total_trades)
    with c8:
        st.metric("平均盈利", f"{report.avg_win:+.2f}%" if report.avg_win else "—")
    with c9:
        st.metric("平均亏损", f"{report.avg_loss:+.2f}%" if report.avg_loss else "—")
    with c10:
        st.metric("平均持仓", f"{report.avg_holding_days:.0f}天")

    # 权益曲线图
    if report.equity_curve is not None and not report.equity_curve.empty:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        eq = report.equity_curve.reset_index()
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=('权益曲线', '回撤 (%)'),
                           vertical_spacing=0.08, row_heights=[0.6, 0.4])

        fig.add_trace(
            go.Scatter(x=eq['date'], y=eq['equity'], mode='lines',
                      name='权益', fill='tozeroy', fillcolor='rgba(39,174,96,0.1)',
                      line=dict(color='#27ae60', width=2)),
            row=1, col=1
        )
        fig.add_hline(y=report.initial_capital, line_dash="dash", line_color="#888",
                      annotation_text="初始资金", row=1, col=1)

        fig.add_trace(
            go.Scatter(x=eq['date'], y=eq['drawdown'], mode='lines',
                      name='回撤', fill='tozeroy', fillcolor='rgba(231,76,60,0.15)',
                      line=dict(color='#e74c3c', width=1.5)),
            row=2, col=1
        )

        fig.update_layout(height=500, showlegend=False, hovermode='x unified',
                         margin=dict(l=20, r=20, t=40, b=20), template='plotly_white')
        fig.update_yaxes(title_text="权益 (元)", row=1, col=1)
        fig.update_yaxes(title_text="回撤 (%)", row=2, col=1)
        st.plotly_chart(fig, use_container_width=True)

    # 交易记录
    if report.trades:
        st.markdown("### 📋 交易记录")
        trade_data = pd.DataFrame([{
            '入场日': t.entry_date, '出场日': t.exit_date,
            '入场价': t.entry_price, '出场价': t.exit_price,
            '盈亏%': f"{t.pnl_pct:+.2f}%", '持仓天数': t.holding_days,
        } for t in report.trades])
        st.dataframe(trade_data, use_container_width=True, hide_index=True)


def display_pattern_report(report):
    """渲染形态识别报告"""
    if report is None:
        return
    st.markdown("---")
    st.markdown("## 📐 形态识别")
    st.caption(report.summary)

    # 支撑阻力位
    col_s, col_r = st.columns(2)
    with col_s:
        st.markdown("#### 🟢 支撑位")
        if report.support_levels:
            for lvl in report.support_levels:
                st.markdown(f"- **{lvl:.2f}**")
        else:
            st.caption("暂无明确的支撑位")
    with col_r:
        st.markdown("#### 🔴 阻力位")
        if report.resistance_levels:
            for lvl in report.resistance_levels:
                st.markdown(f"- **{lvl:.2f}**")
        else:
            st.caption("暂无明确的阻力位")

    # 各形态结果
    st.markdown("### 形态检测")
    cols = st.columns(2)
    for i, pat in enumerate(report.patterns):
        with cols[i % 2]:
            if pat.found:
                icon = '🟢' if pat.type == 'bullish' else '🔴' if pat.type == 'bearish' else '⚪'
                st.markdown(f"""
                <div style="background:#f8f9fa;border-radius:10px;padding:12px;margin:4px 0;
                            border-left:4px solid {'#27ae60' if pat.type == 'bullish' else '#e74c3c' if pat.type == 'bearish' else '#95a5a6'};">
                    <strong>{icon} {pat.name}</strong>
                    <span style="color:#888;font-size:0.85rem;"> 置信度 {pat.confidence}%</span>
                    <p style="margin-top:6px;">{pat.description}</p>
                </div>
                """, unsafe_allow_html=True)
                for d in pat.details:
                    st.caption(f"• {d}")
            else:
                st.markdown(f"""
                <div style="background:#f8f9fa;border-radius:10px;padding:12px;margin:4px 0;
                            border:1px solid #dee2e6;opacity:0.7;">
                    <strong>⚪ {pat.name}</strong>
                    <p style="margin-top:4px;color:#888;">{pat.description}</p>
                </div>
                """, unsafe_allow_html=True)


def display_a_share_report(report):
    """渲染A股多智能体分析报告"""
    if report is None:
        st.warning("A股多智能体分析失败，请稍后重试")
        return
    st.markdown("---")
    st.markdown("## 🇨🇳 A股多智能体分析报告")

    col_ov1, col_ov2 = st.columns(2)
    with col_ov1:
        st.markdown(f"""
        <div style="background:#f8f9fa;border-radius:10px;padding:14px;border:1px solid #dee2e6;">
            <strong>📊 市场概览</strong>
            <p style="margin-top:4px;color:#555;">{report.market_overview}</p>
        </div>
        """, unsafe_allow_html=True)
    with col_ov2:
        st.markdown(f"""
        <div style="background:#f8f9fa;border-radius:10px;padding:14px;border:1px solid #dee2e6;">
            <strong>🏛️ 政策影响</strong>
            <p style="margin-top:4px;color:#555;font-size:0.85rem;">{report.policy_impact}</p>
        </div>
        """, unsafe_allow_html=True)

    st.caption(f"市场情绪: {report.sentiment_summary} | 分析标的: {report.stocks_analyzed} 支持")

    tab1, tab2, tab3 = st.tabs([
        f"🟢 看好 ({len(report.bullish)})",
        f"🟡 谨慎持有 ({len(report.cautious)})",
        f"🔴 不推荐 ({len(report.bearish)})",
    ])

    def _render_rec_list(recs, color):
        if not recs:
            st.info("暂无该分类标的")
            return
        for rec in recs:
            with st.expander(f"{rec.symbol} {rec.name} — 置信度 {rec.confidence}%", expanded=len(recs) <= 3):
                score = rec.composite_score
                bar_pos = min(100, max(0, (score + 100) / 2))
                bar_color = '#27ae60' if score > 0 else '#e74c3c'
                st.markdown(f"""
                <div style="background:#f0f0f0;border-radius:8px;height:16px;margin:4px 0;overflow:hidden;">
                    <div style="width:{bar_pos}%;height:100%;background:{bar_color};border-radius:8px;"></div>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.7rem;color:#888;">
                    <span>-100</span><span>综合: {score:+d}</span><span>+100</span>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("**核心理由**")
                for r in rec.reasons:
                    st.markdown(f"- {r}")
                if rec.suggested_entry_low and rec.suggested_entry_high:
                    st.markdown(f"**建议观察区间:** ¥{rec.suggested_entry_low:.2f} ~ ¥{rec.suggested_entry_high:.2f}")
                if rec.risk_points:
                    st.markdown("**⚠️ 风险点**")
                    for rp in rec.risk_points:
                        st.markdown(f"- {rp}")
                if rec.analyst_consensus:
                    st.caption("分析师共识: " + " | ".join(rec.analyst_consensus))
                st.caption(f"辩论结论: {rec.debate_verdict}")

    with tab1:
        _render_rec_list(report.bullish, '#27ae60')
    with tab2:
        _render_rec_list(report.cautious, '#f39c12')
    with tab3:
        _render_rec_list(report.bearish, '#e74c3c')


def display_sector_report(sector_results: dict):
    """渲染板块分析报告"""
    if not sector_results:
        st.warning("板块分析暂无结果")
        return

    st.markdown("---")
    st.markdown("## 🏛️ 板块聚焦分析")
    st.caption(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    for key, report in sector_results.items():
        if report is None or report.total_analyzed == 0:
            st.warning(f"{report.sector_name if report else key} 暂无分析数据")
            continue

        icon = "📊" if "300" in report.sector_name else "🔬"
        st.markdown(f"### {icon} {report.sector_name}")
        st.caption(report.market_overview)

        tab1, tab2 = st.tabs([
            f"✅ 推荐买入 ({len(report.buy_recommendations)})",
            f"❌ 不推荐 ({len(report.avoid_recommendations)})",
        ])

        with tab1:
            if report.buy_recommendations:
                for rec in report.buy_recommendations:
                    with st.expander(
                        f"{rec.symbol} {rec.name} — 评分 {rec.score:+d} | 置信度 {rec.confidence}%",
                        expanded=True
                    ):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**📈 核心驱动力**")
                            st.markdown(f"{rec.core_driver}")
                            st.markdown(f"**💰 估值状态**")
                            st.markdown(f"{rec.valuation_note}")
                        with col_b:
                            st.markdown(f"**📊 资金/评级**")
                            st.markdown(f"{rec.fund_flow_note}")
                            st.markdown(f"**⚠️ 主要风险**")
                            st.markdown(f"{rec.risk_note}")
                        if rec.detail_reasons:
                            st.caption("详细分析: " + " | ".join(rec.detail_reasons[:6]))
            else:
                st.info("暂无推荐买入标的")

        with tab2:
            if report.avoid_recommendations:
                for rec in report.avoid_recommendations:
                    with st.expander(
                        f"{rec.symbol} {rec.name} — 评分 {rec.score:+d}",
                        expanded=True
                    ):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.markdown(f"**📉 核心利空**")
                            st.markdown(f"{rec.core_driver}")
                            st.markdown(f"**💰 估值状态**")
                            st.markdown(f"{rec.valuation_note}")
                        with col_b:
                            st.markdown(f"**📊 资金面**")
                            st.markdown(f"{rec.fund_flow_note}")
                            st.markdown(f"**⚠️ 风险**")
                            st.markdown(f"{rec.risk_note}")
                        if rec.detail_reasons:
                            st.caption("详细分析: " + " | ".join(rec.detail_reasons[:6]))
            else:
                st.info("暂无明确不推荐标的")


# ── 主入口 ───────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="股票微分预测器",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    init_db()

    # 渲染 Toast 通知动画
    render_toast()

    # ── 实时行情（最先渲染）──
    active_code = st.session_state.get('last_pred_code') or st.session_state.get('preset_code', '600941')
    active_name = st.session_state.get('last_pred_name') or get_stock_name(active_code)
    quote = get_stock_quote(active_code)
    if quote:
        st.markdown(f"### 📡 实时行情 — {active_name}（{active_code}）")
        display_quote_card(quote)

    # 用户会话状态初始化
    if 'user_id' not in st.session_state:
        st.session_state.user_id = None
        st.session_state.username = None

    # Cookie 自动恢复登录
    if st.session_state.user_id is None:
        token = st.query_params.get('r')
        if token:
            try:
                uid = int(token)
                from core import get_db
                conn = get_db()
                cur = conn.cursor()
                try:
                    cur.execute("SELECT username FROM users WHERE id = ?", (uid,))
                    row = cur.fetchone()
                    if row:
                        st.session_state.user_id = uid
                        st.session_state.username = row[0]
                finally:
                    cur.close()
                    conn.close()
            except Exception:
                pass
            st.query_params.clear()
            st.rerun()
        else:
            # 页面刚加载，用 JS 读取 cookie，存在则静默跳转恢复
            import streamlit.components.v1 as components
            components.html("""
            <script>
            (function() {
                var m = document.cookie.match(/(?:^|;\\s*)stock_sess=([^;]*)/);
                if (m && m[1] && !window._cookieChecked) {
                    window._cookieChecked = true;
                    window.location.search = '?r=' + m[1];
                }
            })();
            </script>
            """, height=0)
    with st.sidebar:
        st.title("📈 股票微分预测器")
        st.markdown("基于微分原理的股票买卖建议系统")
        st.markdown("---")

        # ── 用户认证区域 ──
        if st.session_state.user_id is None:
            st.markdown("""
            <div style='background:#f0f2f6; border-radius:8px; padding:12px 10px; margin-bottom:8px; text-align:center'>
                <span style='font-size:1.1em; font-weight:600;'>👤 用户认证</span>
            </div>
            """, unsafe_allow_html=True)
            auth_tab1, auth_tab2 = st.tabs(["🔑 登录", "📝 注册"])
            with auth_tab1:
                login_username = st.text_input("用户名", key="login_user", placeholder="请输入用户名")
                login_password = st.text_input("密码", type="password", key="login_pass", placeholder="请输入密码")
                if st.button("🔑 登录", use_container_width=True, type="primary"):
                    ok, uid, msg = login_user(login_username, login_password)
                    if ok:
                        st.session_state.user_id = uid
                        st.session_state.username = msg
                        import streamlit.components.v1 as components
                        components.html(f"""<script>document.cookie = "stock_sess={uid}; path=/; max-age=2592000";</script>""", height=0)
                        st.rerun()
                    else:
                        st.error(msg)
            with auth_tab2:
                reg_username = st.text_input("用户名", key="reg_user", placeholder="2-32个字符")
                reg_password = st.text_input("密码", type="password", key="reg_pass", placeholder="至少6位")
                if st.button("📝 注册", use_container_width=True):
                    ok, msg = register_user(reg_username, reg_password)
                    if ok:
                        st.success("注册成功，请登录")
                    else:
                        st.error(msg)
        else:
            # 用户信息卡片
            st.markdown(f""""
            <div style='background:linear-gradient(135deg,#667eea,#764ba2); border-radius:10px; padding:14px 12px; margin-bottom:8px; color:white;'>
                <div style='display:flex; align-items:center; gap:10px;'>
                    <span style='font-size:2em;'>👤</span>
                    <div>
                        <div style='font-size:1.15em; font-weight:600;'>{st.session_state.username}</div>
                        <div style='font-size:0.75em; opacity:0.8;'>✅ 已登录</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            col_a, col_b, col_c = st.columns([1, 1, 1])
            with col_a:
                show_wl = st.session_state.get('show_watchlist', True)
                btn_label = "📋 收起" if show_wl else "📋 自选"
                if st.button(btn_label, use_container_width=True):
                    st.session_state.show_watchlist = not show_wl
                    st.rerun()
            with col_b:
                if st.button("🔒 密码", use_container_width=True):
                    st.session_state.show_change_pw = not st.session_state.get('show_change_pw', False)
                    st.rerun()
            with col_c:
                if st.button("🚪 退出", use_container_width=True):
                    st.session_state.user_id = None
                    st.session_state.username = None
                    import streamlit.components.v1 as components
                    components.html("""<script>document.cookie = "stock_sess=; path=/; max-age=0";</script>""", height=0)
                    st.rerun()

            # 修改密码（点击密码按钮后展开）
            if st.session_state.get('show_change_pw', False):
                old_pw = st.text_input("原密码", type="password", key="old_pw", label_visibility="collapsed", placeholder="原密码")
                new_pw = st.text_input("新密码", type="password", key="new_pw", label_visibility="collapsed", placeholder="新密码（至少6位）")
                if st.button("确认修改", use_container_width=True):
                    ok, msg = change_user_password(int(st.session_state.user_id), old_pw, new_pw)
                    if ok:
                        st.success(msg)
                        st.session_state.show_change_pw = False
                        st.rerun()
                    else:
                        st.error(msg)

            # 自选股管理
            if st.session_state.get('show_watchlist', True):
                st.markdown("---")
                st.markdown("### ⭐ 我的自选股")
                wl = get_watchlist(int(st.session_state.user_id))
                if wl:
                    for item in wl:
                        code = item['stock_code']
                        name = item['stock_name'] if item['stock_name'] else ''
                        display = f"{code} {name}" if name else code
                        c1, c2 = st.columns([4, 1])
                        with c1:
                            if st.button(f"📈 {display}", key=f"wl_{code}", use_container_width=True):
                                st.session_state.preset_code = code
                                st.session_state.auto_predict_code = code
                        with c2:
                            if st.button("✕", key=f"wl_del_{code}"):
                                remove_from_watchlist(int(st.session_state.user_id), code)
                                st.rerun()
                else:
                    st.info("💡 还没有自选股，在主页分析后点击“加入自选”即可添加")

            st.markdown("---")

        code = st.text_input(
            "股票代码",
            value=st.session_state.get('preset_code', '600941'),
            placeholder="如: 000001, 600519, 0700.HK"
        ).strip()
        if 'preset_code' in st.session_state and st.session_state.preset_code == code:
            del st.session_state.preset_code

        # 公司名称模糊搜索
        with st.expander("🔍 公司名称模糊查询", expanded=True):
            search_keyword = st.text_input("输入公司名称", key="search_kw", placeholder="如: 平安、茅台、腾讯")
            if search_keyword:
                results = search_stocks(search_keyword)
                if results:
                    st.caption(f"找到 {len(results)} 条结果，点击选中：")
                    for r in results:
                        if st.button(r['display'], key=f"sr_{r['code']}", use_container_width=True):
                            st.session_state.preset_code = r['code']
                            st.session_state.auto_predict_code = r['code']
                            st.rerun()
                else:
                    st.warning("无相关公司信息")

        days = st.slider("分析天数", min_value=60, max_value=500, value=200, step=10)
        smooth_method = st.selectbox("平滑方法", options=["EMA", "S-G"], index=0,
                                      help="EMA=指数加权移动平均, S-G=Savitzky-Golay滤波")
        smooth_period = st.slider("EMA周期", min_value=5, max_value=30, value=12, step=1,
                                   help="仅EMA方法生效，越大越平滑")
        eps = st.slider("阈值 eps", min_value=0.0, max_value=0.1, value=0.01, step=0.005,
                        help="导数绝对值小于此值视为0")
        st.markdown("---")
        auto_refresh = st.checkbox("🔄 自动刷新行情（10秒）", value=True,
                                   help="仅当有最近预测结果时生效")
        multi_agent = st.checkbox("🤖 多智能体分析", value=True,
                                   help="启用多智能体交易分析（技术面+情绪+趋势+多空辩论+风险管理）")
        tech_indicators = st.checkbox("📊 技术指标分析", value=True,
                                       help="MACD / KDJ / RSI / BOLL / WR / BIAS 综合评分")
        backtest_enabled = st.checkbox("📈 策略回测", value=True,
                                        help="基于导数信号的策略回测，含收益曲线和夏普比率")
        pattern_enabled = st.checkbox("📐 形态识别", value=True,
                                       help="头肩顶底 / 双顶双底 / 三角形整理 / 支撑阻力位")
        a_share_analysis = st.checkbox("🇨🇳 A股多智能体分析", value=True,
                                        help="A股专属四分析师（基本面+舆情+政策+技术面）+ 多空辩论 + 分类推荐")
        predict_btn = st.button("🚀 开始预测", type="primary", use_container_width=True)
        st.caption("### 规则速查表")
        st.markdown("""
        | d1 | d2 | d3 | 信号 |
        |---|---|---|---|
        | ✅+ | ✅+ | ≥0 | 🟢买入 |
        | ✅+ | ✅+ | <0 | ⚪观望 |
        | ✅+ | ❌- | <0 | 🔴卖出 |
        | ✅+ | ❌- | ≥0 | 🟡持有 |
        | ❌- | ❌- | ≤0 | 🔴卖出 |
        | ❌- | ❌- | >0 | ⚪观望 |
        | ❌- | ✅+ | >0 | 🟢买入 |
        | ❌- | ✅+ | ≤0 | 🟡持有 |
        """)

    # ── 顶部导航栏 ──
    NAV_TABS = ["📈 全部", "🤖 多智能体", "📊 技术指标", "📈 策略回测", "📐 形态识别", "🇨🇳 A股分析", "🏛️ 板块分析"]
    if 'nav_active' not in st.session_state:
        st.session_state.nav_active = "📈 全部"

    cols = st.columns(len(NAV_TABS))
    for i, tab in enumerate(NAV_TABS):
        with cols[i]:
            is_active = st.session_state.nav_active == tab
            btn_label = f"**{tab}**" if is_active else tab
            if st.button(btn_label, key=f"navbtn_{i}", use_container_width=True,
                        type="primary" if is_active else "secondary"):
                st.session_state.nav_active = tab
                st.rerun()

    show_all = st.session_state.nav_active == "📈 全部"

    # 自动预测触发（来自自选股点击或"再次预测"按钮）
    if st.session_state.get('auto_predict_code'):
        code = st.session_state.auto_predict_code
        del st.session_state.auto_predict_code
        # 提前设置，让页面顶部实时行情立即显示
        st.session_state.last_pred_code = code
        st.session_state.last_pred_name = get_stock_name(code)
        predict_btn = True

    if predict_btn:
        if not code:
            st.error("请输入股票代码")
            return

        smooth_method_lower = smooth_method.lower()
        if smooth_method_lower == 's-g':
            smooth_method_lower = 'sg'

        with st.spinner(f"正在获取 {code} 数据..."):
            _clear_captured_logs()
            df = get_stock_data(code, days=days)

        if df is None or df.empty:
            st.error(f"无法获取 {code} 的数据，请检查代码是否正确或网络连接")
            logs = _get_captured_logs()
            if logs.strip():
                with st.expander("🔍 查看详细日志"):
                    st.text(logs.strip())
            return

        with st.spinner("正在计算导数..."):
            df_result = calculate_derivatives(
                df, smooth_method=smooth_method_lower,
                smooth_period=smooth_period, eps=eps
            )

        with st.spinner("正在生成交易信号..."):
            signal_info = generate_signal(df_result, eps=eps)
            save_signal_to_db(
                code, signal_info['date'], signal_info['signal'],
                signal_info['strength'], signal_info['action'],
                signal_info['d1'], signal_info['d2'], signal_info['d3']
            )

        stock_name = get_stock_name(code)

        # 持久化预测结果，供自选股按钮使用
        st.session_state.last_pred_code = code
        st.session_state.last_pred_name = stock_name
        st.session_state.last_pred_signal = signal_info

        # ── 用户功能：保存预测 ──
        if st.session_state.user_id is not None:
            save_prediction_to_db(int(st.session_state.user_id), code, stock_name, signal_info)

        # 1. 关键指标行
        display_key_metrics(df)

        # 2. 信号卡片
        display_signal_card(signal_info, code=code, name=stock_name)

        # 3. 导数解读
        display_derivative_explanation(signal_info)

        # 4. 近期表现
        st.markdown("### 📈 近期表现")
        display_performance_summary(df)

        # 5. K线图 + 拐点标注
        st.markdown("### 📊 可视化图表")
        fig = plot_dashboard(df, df_result, signal_info, code=code, name=stock_name)
        st.plotly_chart(fig, use_container_width=True)

        # 6. 多智能体分析
        if multi_agent and (show_all or st.session_state.nav_active == "🤖 多智能体"):
            with st.spinner("🤖 多智能体分析中..."):
                ma_report = run_multi_agent_analysis(
                    code, days=days, smooth_method=smooth_method_lower,
                    smooth_period=smooth_period, eps=eps
                )
                display_multi_agent_report(ma_report)
            if ma_report:
                st.session_state.last_ma_report = ma_report

        # 7. 技术指标分析
        if tech_indicators and (show_all or st.session_state.nav_active == "📊 技术指标"):
            with st.spinner("📊 技术指标计算中..."):
                tech_report = run_technical_analysis(df)
                display_technical_report(tech_report)

        # 8. 策略回测
        if backtest_enabled and (show_all or st.session_state.nav_active == "📈 策略回测"):
            with st.spinner("📈 策略回测中..."):
                bt_report = run_backtest(df, df_result)
                display_backtest_report(bt_report)

        # 9. 形态识别
        if pattern_enabled and (show_all or st.session_state.nav_active == "📐 形态识别"):
            with st.spinner("📐 形态识别中..."):
                pat_report = run_pattern_recognition(df)
                display_pattern_report(pat_report)

        # 10. A股多智能体分析
        if a_share_analysis and (show_all or st.session_state.nav_active == "🇨🇳 A股分析"):
            with st.spinner("🇨🇳 A股多智能体分析中（基本面+舆情+政策+技术面）..."):
                a_report = run_a_share_analysis([code])
                display_a_share_report(a_report)

        st.markdown("### 📋 原始数据表格（最近20条）")
        display_df = df_result.tail(20).copy()
        display_df = display_df.rename(columns={
            'date': '日期', 'close': '收盘价', 'price_smooth': '平滑价',
            'd1': '一阶导', 'd2': '二阶导', 'd3': '三阶导'
        })
        display_df['日期'] = display_df['日期'].apply(_fmt_date)
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("### 📋 近期信号历史")
        try:
            from core import get_db
            conn = get_db()
            cur = conn.cursor()
            try:
                cur.execute(
                    "SELECT date, `signal`, strength, `action` FROM signals WHERE code = ? ORDER BY date DESC LIMIT 20",
                    (code,)
                )
                rows = cur.fetchall()
                if rows:
                    hist_df = pd.DataFrame([dict(row) for row in rows])
                    hist_df = hist_df.rename(columns={'date': '日期', 'signal': '信号', 'strength': '趋势', 'action': '建议'})
                    hist_df['日期'] = hist_df['日期'].apply(_fmt_date)
                    st.dataframe(hist_df[['日期', '信号', '趋势', '建议']], use_container_width=True, hide_index=True)
                else:
                    st.info("暂无历史信号记录")
            finally:
                cur.close()
                conn.close()
        except Exception as e:
            st.warning(f"读取信号历史失败: {e}")

    # ── 多智能体报告（持久化，自动刷新时展示）──
    if (st.session_state.get('last_ma_report') and not predict_btn
            and (show_all or st.session_state.nav_active == "🤖 多智能体")):
        st.markdown("---")
        display_multi_agent_report(st.session_state.last_ma_report)

    # ── 板块分析（自动刷新 + 持久化展示）──
    if auto_refresh and st.session_state.get('last_pred_code') and 'last_sector_results' not in st.session_state:
        with st.spinner("🏛️ 正在分析沪深300 + 科创50成分股，预计需要1-2分钟..."):
            st.session_state.last_sector_results = run_sector_analysis()

    if (st.session_state.get('last_sector_results') and not predict_btn
            and (show_all or st.session_state.nav_active == "🏛️ 板块分析")):
        display_sector_report(st.session_state.last_sector_results)

    # ── 自动刷新 ──
    if auto_refresh and st.session_state.get('last_pred_code'):
        time.sleep(10)
        st.rerun()

    # ── 自选股操作（持久化，不随预测结果消失）──
    if st.session_state.user_id is not None and st.session_state.get('last_pred_code'):
        code = st.session_state.last_pred_code
        stock_name = st.session_state.last_pred_name
        col_wl1, col_wl2, col_wl3 = st.columns([1, 1, 3])
        with col_wl1:
            if is_in_watchlist(int(st.session_state.user_id), code):
                if st.button("⭐ 已收藏", use_container_width=True, key="wl_remove_persist"):
                    remove_from_watchlist(int(st.session_state.user_id), code)
                    notify("已从自选移除", "error")
                    st.rerun()
            else:
                if st.button("☆ 加入自选", use_container_width=True, key="wl_add_persist"):
                    ok, msg = add_to_watchlist(int(st.session_state.user_id), code, stock_name)
                    if ok:
                        notify(msg, "success")
                        st.rerun()
                    else:
                        notify(msg, "warning")
        with col_wl2:
            if st.button("🔄 再次预测", use_container_width=True, key="wl_predict_again"):
                st.session_state.auto_predict_code = code
                st.rerun()

    # ── 用户预测历史 ──
    if st.session_state.user_id is not None:
        st.markdown("### 📋 我的预测历史")
        history = get_predictions(int(st.session_state.user_id), limit=30)
        if history:
            hist_data = pd.DataFrame(history)
            hist_data['created_at'] = hist_data['created_at'].apply(_fmt_date)
            hist_data = hist_data.rename(columns={
                'stock_code': '代码', 'stock_name': '名称', 'signal': '信号',
                'strength': '趋势', 'action': '建议', 'created_at': '时间',
                'close': '价格'
            })
            hist_data = hist_data[['时间', '代码', '名称', '信号', '趋势', '建议', '价格', 'd1', 'd2', 'd3']]
            st.dataframe(hist_data, use_container_width=True, hide_index=True)
        else:
            st.info("暂无预测历史，开始预测后会自动保存")

    if not predict_btn:
        st.markdown("""
        ## 👈 请在侧边栏输入股票代码并点击"开始预测"

        ### 支持的市场
        - **A股**：6位数字（如 `000001`）或 `.SZ`/`.SS` 后缀
        - **港股**：数字 + `.HK`（如 `0700.HK`、`9988.HK`）

        ### 原理简介
        本系统通过对平滑后的价格曲线求一阶、二阶、三阶导数，识别价格变化的方向、加速度和动能衰竭，
        从而给出**买入 / 卖出 / 持有 / 观望**的明确建议。
        """)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(label="一阶导数 d1", value="方向", delta="趋势方向")
        with col2:
            st.metric(label="二阶导数 d2", value="加速度", delta="拐点识别")
        with col3:
            st.metric(label="三阶导数 d3", value="动能", delta="衰竭检测")


if __name__ == "__main__":
    main()
