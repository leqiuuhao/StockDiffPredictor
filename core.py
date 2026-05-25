import pandas as pd
import numpy as np
import sqlite3
import logging
from datetime import datetime, timedelta, date
import re
import sys
import os
from config import DB_PATH, PASSWORD_SALT, PASSWORD_ITERATIONS, CACHE_MAX_AGE_HOURS, REQUEST_TIMEOUT

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# SQLite 数据库路径（配置文件，随项目一起发布）
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stock_cache.db')


def get_db():
    """获取 SQLite 数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

_patched = False


def _patch_requests_for_stock_data():
    global _patched
    if _patched:
        return
    _patched = True
    try:
        import requests
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        class StockDataAdapter(HTTPAdapter):
            def send(self, request, **kwargs):
                if 'timeout' not in kwargs or kwargs['timeout'] is None:
                    kwargs['timeout'] = 15
                extra_headers = kwargs.pop('headers', None)
                if extra_headers:
                    for k, v in extra_headers.items():
                        request.headers.setdefault(k, v)
                request.headers.setdefault('User-Agent',
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
                    '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
                request.headers.setdefault('Accept',
                    'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8')
                request.headers.setdefault('Accept-Language', 'zh-CN,zh;q=0.9,en;q=0.8')
                request.headers.setdefault('Accept-Encoding', 'gzip, deflate')
                request.headers.setdefault('Connection', 'keep-alive')
                return super().send(request, **kwargs)

        retry_strategy = Retry(
            total=3,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=['GET', 'POST']
        )
        adapter = StockDataAdapter(max_retries=retry_strategy)
        session = requests.Session()
        session.mount('https://', adapter)
        session.mount('http://', adapter)
        logger.info("requests 已打补丁（浏览器头+重试+超时）")
    except Exception as e:
        logger.warning(f"requests 打补丁失败: {e}")


def init_db():
    """初始化 SQLite 数据库（自动创建表）"""
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    password TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS watchlist (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    stock_code TEXT NOT NULL,
                    stock_name TEXT DEFAULT '',
                    added_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(user_id, stock_code)
                );
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    stock_code TEXT NOT NULL,
                    stock_name TEXT DEFAULT '',
                    signal TEXT,
                    strength TEXT,
                    action TEXT,
                    d1 REAL DEFAULT 0,
                    d2 REAL DEFAULT 0,
                    d3 REAL DEFAULT 0,
                    close REAL DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS stock_data (
                    code TEXT NOT NULL,
                    date TEXT NOT NULL,
                    open REAL DEFAULT 0,
                    high REAL DEFAULT 0,
                    low REAL DEFAULT 0,
                    close REAL DEFAULT 0,
                    volume REAL DEFAULT 0,
                    updated_at TEXT,
                    PRIMARY KEY (code, date)
                );
                CREATE TABLE IF NOT EXISTS signals (
                    code TEXT NOT NULL,
                    date TEXT NOT NULL,
                    signal TEXT,
                    strength TEXT,
                    action TEXT,
                    d1 REAL DEFAULT 0,
                    d2 REAL DEFAULT 0,
                    d3 REAL DEFAULT 0,
                    updated_at TEXT,
                    PRIMARY KEY (code, date)
                );
            """)
            conn.commit()
            logger.info("SQLite 数据库初始化成功")
        finally:
            cur.close()
    except Exception as e:
        logger.error(f"SQLite 数据库初始化失败: {e}")
        raise
    finally:
        conn.close()


# ── 用户管理 ───────────────────────────────────────────────────

import hashlib


def _hash_password(password: str) -> str:
    salt = PASSWORD_SALT
    return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt, PASSWORD_ITERATIONS).hex()


def register_user(username: str, password: str) -> tuple[bool, str]:
    username = username.strip()
    if not username or not password:
        return False, '用户名和密码不能为空'
    if len(username) < 2 or len(username) > 32:
        return False, '用户名长度需在2-32个字符之间'
    if len(password) < 6:
        return False, '密码长度不能少于6位'
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT id FROM users WHERE username = ?", (username,))
            if cur.fetchone():
                return False, '用户名已存在'
            hashed = _hash_password(password)
            cur.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed))
            conn.commit()
            user_id = cur.lastrowid
            return True, str(user_id)
        finally:
            cur.close()
    finally:
        conn.close()


def login_user(username: str, password: str) -> tuple[bool, str, str]:
    username = username.strip()
    if not username or not password:
        return False, '', '用户名和密码不能为空'
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT id, username, password FROM users WHERE username = ?", (username,))
            user = cur.fetchone()
            if not user:
                return False, '', '用户名或密码错误'
            if _hash_password(password) != user['password']:
                return False, '', '用户名或密码错误'
            return True, str(user['id']), user['username']
        finally:
            cur.close()
    finally:
        conn.close()


def change_user_password(user_id: int, old_password: str, new_password: str) -> tuple[bool, str]:
    if not new_password or len(new_password) < 6:
        return False, '新密码长度不能少于6位'
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT password FROM users WHERE id = ?", (user_id,))
            user = cur.fetchone()
            if not user:
                return False, '用户不存在'
            if _hash_password(old_password) != user['password']:
                return False, '原密码错误'
            cur.execute("UPDATE users SET password = ? WHERE id = ?", (_hash_password(new_password), user_id))
            conn.commit()
            return True, '密码修改成功'
        finally:
            cur.close()
    finally:
        conn.close()


# ── 自选股管理 ─────────────────────────────────────────────────

def add_to_watchlist(user_id: int, stock_code: str, stock_name: str = '') -> tuple[bool, str]:
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT id FROM watchlist WHERE user_id = ? AND stock_code = ?", (user_id, stock_code))
            if cur.fetchone():
                return False, '该股票已在自选列表中'
            cur.execute("INSERT INTO watchlist (user_id, stock_code, stock_name) VALUES (?, ?, ?)", (user_id, stock_code, stock_name))
            conn.commit()
            return True, '添加成功'
        finally:
            cur.close()
    finally:
        conn.close()


def remove_from_watchlist(user_id: int, stock_code: str) -> bool:
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("DELETE FROM watchlist WHERE user_id = ? AND stock_code = ?", (user_id, stock_code))
            conn.commit()
            return True
        finally:
            cur.close()
    finally:
        conn.close()


def get_watchlist(user_id: int) -> list:
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT stock_code, stock_name, added_at FROM watchlist WHERE user_id = ? ORDER BY added_at DESC", (user_id,))
            rows = cur.fetchall()
            return [{'stock_code': r['stock_code'], 'stock_name': r['stock_name'], 'added_at': str(r['added_at'])} for r in rows]
        finally:
            cur.close()
    finally:
        conn.close()


def is_in_watchlist(user_id: int, stock_code: str) -> bool:
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("SELECT id FROM watchlist WHERE user_id = ? AND stock_code = ?", (user_id, stock_code))
            return cur.fetchone() is not None
        finally:
            cur.close()
    finally:
        conn.close()


# ── 预测历史 ───────────────────────────────────────────────────

def save_prediction_to_db(user_id: int, code: str, stock_name: str, signal_info: dict):
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("""
                INSERT INTO predictions (user_id, stock_code, stock_name, `signal`, strength, `action`, d1, d2, d3, `close`)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, code, stock_name, signal_info['signal'], signal_info['strength'],
                  signal_info['action'], signal_info['d1'], signal_info['d2'], signal_info['d3'],
                  signal_info['close']))
            conn.commit()
        finally:
            cur.close()
    finally:
        conn.close()


def get_predictions(user_id: int, limit: int = 50) -> list:
    conn = get_db()
    try:
        cur = conn.cursor()
        try:
            cur.execute("""
                SELECT stock_code, stock_name, `signal`, strength, `action`, d1, d2, d3, `close`, created_at
                FROM predictions WHERE user_id = ? ORDER BY created_at DESC LIMIT ?
            """, (user_id, limit))
            rows = cur.fetchall()
            return [{'stock_code': r['stock_code'], 'stock_name': r['stock_name'],
                     'signal': r['signal'], 'strength': r['strength'],
                     'action': r['action'], 'd1': r['d1'], 'd2': r['d2'],
                     'd3': r['d3'], 'close': r['close'],
                     'created_at': str(r['created_at'])} for r in rows]
        finally:
            cur.close()
    finally:
        conn.close()


def detect_market(code: str) -> str:
    code = code.strip().upper()
    if code.endswith('.HK'):
        return 'hk'
    if code.endswith('.SZ') or code.endswith('.SS'):
        return 'a'
    if re.match(r'^\d{6}$', code):
        return 'a'
    if code.endswith('.SH') or code.endswith('.SZ'):
        return 'a'
    return 'a'  # 默认按A股处理


def normalize_a_code(code: str) -> str:
    code = code.strip().upper()
    if re.match(r'^\d{6}$', code):
        if code.startswith('6') or code.startswith('9'):
            return f"{code}.SH"
        elif code.startswith('0') or code.startswith('3') or code.startswith('2'):
            return f"{code}.SZ"
        else:
            return code
    return code


def search_stocks(keyword: str) -> list[dict]:
    """模糊搜索股票（公司名称或代码），返回匹配列表"""
    import requests
    import codecs

    keyword = keyword.strip()
    if not keyword:
        return []

    results = []
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://gu.qq.com/',
    }

    try:
        url = f'https://smartbox.gtimg.cn/s3/?q={keyword}&t=all'
        resp = requests.get(url, headers=headers, timeout=8)
        resp.encoding = 'gbk'
        text = resp.text

        # 格式: v_hint="market~code~\uXXXX~pinyin~type^..."
        match = re.search(r'v_hint\s*=\s*"([^"]*)"', text)
        if match:
            raw = match.group(1)
            entries = raw.split('^')
            for entry in entries:
                parts = entry.split('~')
                if len(parts) >= 3:
                    raw_name = parts[2].strip()
                    code = parts[1].strip()
                    # 解码 \uXXXX unicode 转义
                    try:
                        name = codecs.decode(raw_name, 'unicode_escape')
                    except Exception:
                        name = raw_name
                    if name and code and re.match(r'^\d', code):
                        results.append({
                            'name': name,
                            'code': code,
                            'display': f"{code} {name}",
                        })
    except Exception as e:
        logger.warning(f"股票搜索失败: {e}")

    # 去重
    seen = set()
    unique = []
    for r in results:
        if r['code'] not in seen:
            seen.add(r['code'])
            unique.append(r)
    return unique[:15]


def get_stock_name(code: str) -> str:
    """获取股票名称"""
    import requests

    code = code.strip().upper()
    market = detect_market(code)
    raw_code = re.sub(r'\..*', '', code)

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Referer': 'https://finance.sina.com.cn/',
    }

    try:
        if market == 'a':
            a_code = normalize_a_code(code)
            prefix = 'sh' if a_code.endswith('.SH') else 'sz'
            symbol = f'{prefix}{raw_code}'
            url = f'https://hq.sinajs.cn/list={symbol}'
            resp = requests.get(url, headers=headers, timeout=10)
            resp.encoding = 'gbk'
            match = re.search(r'"([^"]+)"', resp.text)
            if match:
                fields = match.group(1).split(',')
                if fields and fields[0]:
                    return fields[0]
        elif market == 'hk':
            hk_code = raw_code.zfill(5)
            url = f'https://qt.gtimg.cn/q=hk{hk_code}'
            resp = requests.get(url, headers={**headers, 'Referer': 'https://gu.qq.com/'}, timeout=10)
            resp.encoding = 'gbk'
            match = re.search(r'~([^~]+)~', resp.text)
            if match:
                return match.group(1)
    except Exception as e:
        logger.warning(f"获取股票名称失败: {e}")

    return code


def get_stock_quote(code: str) -> dict | None:
    """获取实时行情（腾讯接口，88字段）"""
    import requests

    code = code.strip().upper()
    market = detect_market(code)
    raw_code = re.sub(r'\..*', '', code)

    if market == 'a':
        a_code = normalize_a_code(code)
        prefix = 'sh' if a_code.endswith('.SH') else 'sz'
        tencent_symbol = f'{prefix}{raw_code}'
    elif market == 'hk':
        tencent_symbol = f'hk{raw_code.zfill(5)}'
    else:
        return None

    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Referer': 'https://gu.qq.com/',
        }
        url = f'https://qt.gtimg.cn/q={tencent_symbol}'
        resp = requests.get(url, headers=headers, timeout=10)
        resp.encoding = 'gbk'
        match = re.search(r'"([^"]+)"', resp.text)
        if not match:
            return None
        f = match.group(1).split('~')
        if len(f) < 54:
            return None

        vol_shou = float(f[36]) if f[36] else 0
        amount_wan = float(f[37]) if f[37] else 0

        def _fmt_volume(shou: float) -> str:
            if shou >= 1e8:
                return f'{shou / 1e8:.2f}亿手'
            elif shou >= 1e4:
                return f'{shou / 1e4:.2f}万手'
            return f'{shou:.0f}手'

        def _fmt_amount(wan: float) -> str:
            if wan >= 1e4:
                return f'{wan / 1e4:.2f}亿元'
            elif wan >= 1:
                return f'{wan:.2f}万元'
            return f'{wan * 10000:.0f}元'

        def _fmt_mcap(v: float) -> str:
            if v >= 1e4:
                return f'{v / 1e4:.2f}万亿'
            return f'{v:.2f}亿'

        return {
            'name': f[1],
            'price': f[3],
            'change': f[31],
            'change_pct': f[32],
            'open': f[5],
            'prev_close': f[4],
            'high': f[33],
            'low': f[34],
            'limit_up': f[47],
            'limit_down': f[48],
            'avg_price': f[51],
            'volume': _fmt_volume(vol_shou),
            'amount': _fmt_amount(amount_wan),
            'volume_ratio': f[49],
            'amplitude': f[43],
            'turnover': f[38],
            'pe_ttm': f[39],
            'pe_dynamic': f[52],
            'pe_static': f[53],
            'total_mcap': _fmt_mcap(float(f[45]) if f[45] else 0),
            'circulating_mcap': _fmt_mcap(float(f[44]) if f[44] else 0),
        }
    except Exception as e:
        logger.warning(f"获取行情失败: {e}")
        return None


def _fetch_kline_from_tencent(tencent_symbol: str, days: int, adj: str = 'qfq',
                                volume_multiplier: float = 1.0) -> pd.DataFrame | None:
    """腾讯财经日K线 —— 支持 A股/HK/美股"""
    import requests

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': 'https://gu.qq.com/',
    }

    try:
        url = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
        resp = requests.get(url, params={
            'param': f'{tencent_symbol},day,,,{days + 60},{adj}'
        }, headers=headers, timeout=15)
        data = resp.json()
        stock_data = data.get('data', {}).get(tencent_symbol, {})
        klines = (stock_data.get('qfqday') or stock_data.get('day') or [])
        if klines:
            rows = []
            for k in klines:
                if len(k) >= 6:
                    vol = float(str(k[5]).replace(',', '')) * volume_multiplier
                    rows.append({
                        'date': k[0], 'open': float(k[1]), 'high': float(k[2]),
                        'low': float(k[3]), 'close': float(k[4]), 'volume': vol
                    })
            if rows:
                df = pd.DataFrame(rows)
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                df = df.dropna(subset=['close'])
                logger.info(f"Tencent API 获取成功 ({tencent_symbol})，{len(df)} 条数据")
                return df
    except Exception as e:
        logger.warning(f"Tencent API 失败 ({tencent_symbol}): {e}")
    return None


def _fetch_a_stock_kline(raw_code: str, market_suffix: str, days: int) -> pd.DataFrame | None:
    """抓取A股日K线 —— Sina 财经 API，腾讯财经兜底"""
    import requests
    import json

    prefix = 'sh' if market_suffix == '.SH' else 'sz'
    symbol = f"{prefix}{raw_code}"

    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Referer': 'https://finance.sina.com.cn/',
    }

    try:
        url = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
        resp = requests.get(url, params={
            'symbol': symbol, 'scale': '240', 'ma': 'no', 'datalen': str(days + 60)
        }, headers=headers, timeout=15)
        text = resp.text.strip()
        if text and not text.startswith('null'):
            data = json.loads(text)
            if isinstance(data, list) and len(data) > 0:
                df = pd.DataFrame(data)
                df.rename(columns={'day': 'date', 'open': 'open', 'high': 'high',
                                   'low': 'low', 'close': 'close', 'volume': 'volume'}, inplace=True)
                df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
                for col in ['open', 'high', 'low', 'close', 'volume']:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
                df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                df = df.dropna(subset=['close'])
                if not df.empty:
                    logger.info(f"Sina API 获取成功，{len(df)} 条数据")
                    return df
    except Exception as e:
        logger.warning(f"Sina API 失败: {e}")

    df = _fetch_kline_from_tencent(symbol, days, adj='qfq', volume_multiplier=100)
    if df is not None:
        return df

    return None


def get_stock_data(code: str, days: int = 200) -> pd.DataFrame | None:
    _patch_requests_for_stock_data()

    code = code.strip().upper()
    market = detect_market(code)
    logger.info(f"检测到市场: {market}, 代码: {code}")

    cached_df = load_from_cache(code, max_age_hours=CACHE_MAX_AGE_HOURS)
    if cached_df is not None and len(cached_df) >= days:
        logger.info(f"从缓存加载 {code} 数据，共 {len(cached_df)} 条")
        return cached_df

    df = None
    try:
        if market == 'a':
            raw_code = re.sub(r'\..*', '', code)
            a_code = normalize_a_code(code)
            market_suffix = '.SH' if a_code.endswith('.SH') else '.SZ'
            logger.info(f"A股代码: raw={raw_code}, suffix={market_suffix}")
            df = _fetch_a_stock_kline(raw_code, market_suffix, days)

            if df is None or df.empty:
                logger.warning("Sina/Tencent 全部失败，尝试 yfinance 兜底...")
                try:
                    import yfinance as yf
                    yf_code = raw_code + ('.SS' if market_suffix == '.SH' else '.SZ')
                    ticker = yf.Ticker(yf_code)
                    df = ticker.history(period=f"{days + 30}d")
                    if df is not None and not df.empty:
                        df.reset_index(inplace=True)
                        df.rename(columns={
                            'Date': 'date', 'Open': 'open', 'High': 'high',
                            'Low': 'low', 'Close': 'close', 'Volume': 'volume'
                        }, inplace=True)
                        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                        df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
                        logger.info(f"yfinance 兜底成功，{len(df)} 条数据")
                except Exception as ye:
                    logger.error(f"yfinance 兜底也失败: {ye}")
                    return None

        elif market == 'hk':
            raw_code = re.sub(r'\..*', '', code)
            hk_code = raw_code.zfill(5)
            tencent_symbol = f'hk{hk_code}'
            logger.info(f"港股代码: raw={raw_code}, tencent={tencent_symbol}")
            df = _fetch_kline_from_tencent(tencent_symbol, days, adj='qfq')

            if df is None or df.empty:
                logger.warning("Tencent 失败，尝试 yfinance 兜底...")
                try:
                    import yfinance as yf
                    yf_code = raw_code + '.HK'
                    ticker = yf.Ticker(yf_code)
                    df = ticker.history(period=f"{days + 30}d")
                    if df is not None and not df.empty:
                        df.reset_index(inplace=True)
                        df.rename(columns={
                            'Date': 'date', 'Open': 'open', 'High': 'high',
                            'Low': 'low', 'Close': 'close', 'Volume': 'volume'
                        }, inplace=True)
                        df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
                        df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
                        logger.info(f"yfinance 兜底成功，{len(df)} 条数据")
                except Exception as ye:
                    logger.error(f"yfinance 兜底也失败: {ye}")
                    return None

        else:
            logger.error(f"不支持的市场: {market}")
            return None
    except Exception as e:
        logger.error(f"获取数据失败: {e}")
        return None

    if df is None or df.empty:
        logger.warning(f"{code} 未获取到数据")
        return None

    df = df.dropna(subset=['close'])
    df = df.sort_values('date').tail(days).reset_index(drop=True)
    save_to_db(df, code)
    logger.info(f"{code} 获取 {len(df)} 条数据，已缓存")
    return df


def load_from_cache(code: str, max_age_hours: int = 4) -> pd.DataFrame | None:
    try:
        conn = get_db()
        cur = conn.cursor()
        try:
            cur.execute("SELECT MAX(updated_at) FROM stock_data WHERE code = ?", (code,))
            row = cur.fetchone()
            if row['MAX(updated_at)'] is None:
                conn.close()
                return None
            last_update = row['MAX(updated_at)']
            if isinstance(last_update, str):
                last_update = datetime.fromisoformat(last_update)
            if datetime.now() - last_update > timedelta(hours=max_age_hours):
                conn.close()
                return None
            query = "SELECT date, open, high, low, close, volume FROM stock_data WHERE code = ? ORDER BY date"
            df = pd.read_sql_query(query, conn, params=(code,))
            if df.empty:
                return None
            df['date'] = pd.to_datetime(df['date']).dt.strftime('%Y-%m-%d')
            return df
        finally:
            cur.close()
            conn.close()
    except Exception as e:
        logger.warning(f"读取缓存失败: {e}")
        return None


def save_to_db(df: pd.DataFrame, code: str):
    try:
        conn = get_db()
        cur = conn.cursor()
        try:
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            for _, row in df.iterrows():
                cur.execute("""
                    INSERT OR REPLACE INTO stock_data (code, date, open, high, low, close, volume, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """, (code, str(row['date']), float(row['open']), float(row['high']),
                      float(row['low']), float(row['close']), float(row.get('volume', 0)), now))
            conn.commit()
        finally:
            cur.close()
            conn.close()
    except Exception as e:
        logger.warning(f"保存缓存失败: {e}")


def save_signal_to_db(code: str, date: str, signal: str, strength: str,
                      action: str, d1: float, d2: float, d3: float):
    try:
        conn = get_db()
        cur = conn.cursor()
        try:
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            cur.execute("""
                INSERT OR REPLACE INTO signals (code, date, `signal`, strength, `action`, d1, d2, d3, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (code, date, signal, strength, action, d1, d2, d3, now))
            conn.commit()
        finally:
            cur.close()
            conn.close()
    except Exception as e:
        logger.warning(f"\u4fdd\u5b58\u4fe1\u53f7\u5931\u8d25: {e}")

def smooth_price(close_series: pd.Series, method: str = 'ema', period: int = 12) -> pd.Series:
    series = close_series.copy().astype(float)
    pct_change = series.pct_change().abs()
    for i in range(1, len(series)):
        if pct_change.iloc[i] > 0.20:
            next_idx = i + 1
            if next_idx < len(series):
                next_pct = abs((series.iloc[next_idx] - series.iloc[i]) / series.iloc[i])
                if next_pct > 0.15:
                    reverse_check = (series.iloc[i] - series.iloc[i - 1]) * \
                                    (series.iloc[next_idx] - series.iloc[i])
                    if reverse_check < 0:
                        series.iloc[i] = series.iloc[i - 1]
                        logger.info(f"索引 {i} 检测到跳空噪音，已用前值填充")
    if method == 'sg':
        from scipy.signal import savgol_filter
        window = min(11, len(series) - (1 if len(series) % 2 == 0 else 0))
        if window % 2 == 0:
            window -= 1
        window = max(3, window)
        poly = min(3, window - 1)
        smoothed = savgol_filter(series.values, window_length=window, polyorder=poly)
        return pd.Series(smoothed, index=series.index)
    else:
        alpha = 2.0 / (period + 1)
        smoothed = series.ewm(alpha=alpha, adjust=False).mean()
        return smoothed


def calculate_derivatives(df: pd.DataFrame, smooth_method: str = 'ema',
                          smooth_period: int = 12, eps: float = 0.01) -> pd.DataFrame:
    result = df[['date', 'close']].copy()
    result['price_smooth'] = smooth_price(df['close'], method=smooth_method, period=smooth_period)
    result['d1'] = result['price_smooth'].diff().fillna(0)
    result['d2'] = result['d1'].diff().fillna(0)
    result['d3'] = result['d2'].diff().fillna(0)
    result['d1'] = result['d1'].apply(lambda x: 0.0 if abs(x) < eps else x)
    result['d2'] = result['d2'].apply(lambda x: 0.0 if abs(x) < eps else x)
    result['d3'] = result['d3'].apply(lambda x: 0.0 if abs(x) < eps else x)
    return result


def sign(x: float, eps: float = 0.01) -> int:
    if abs(x) < eps:
        return 0
    return 1 if x > 0 else -1


def check_top_divergence(df_result: pd.DataFrame) -> bool:
    if len(df_result) < 10:
        return False
    recent = df_result.tail(10)
    latest_price = recent['price_smooth'].iloc[-1]
    max_price_10 = recent['price_smooth'].max()
    if abs(latest_price - max_price_10) < 1e-6:
        prev_high_idx = recent['price_smooth'].idxmax()
        if prev_high_idx == recent.index[-1]:
            prev_prices = recent.iloc[:-1]
            prev_high_idx = prev_prices['price_smooth'].idxmax()
            max_price_10 = recent['price_smooth'].loc[prev_high_idx]
        latest_d2 = recent['d2'].iloc[-1]
        prev_d2 = recent['d2'].loc[prev_high_idx]
        if latest_price > recent['price_smooth'].iloc[-6:-1].mean() and latest_d2 < prev_d2:
            return True
    return False


def check_bottom_divergence(df_result: pd.DataFrame) -> bool:
    if len(df_result) < 10:
        return False
    recent = df_result.tail(10)
    latest_price = recent['price_smooth'].iloc[-1]
    min_price_10 = recent['price_smooth'].min()
    if abs(latest_price - min_price_10) < 1e-6:
        prev_low_idx = recent['price_smooth'].idxmin()
        if prev_low_idx == recent.index[-1]:
            prev_prices = recent.iloc[:-1]
            prev_low_idx = prev_prices['price_smooth'].idxmin()
            min_price_10 = recent['price_smooth'].loc[prev_low_idx]
        latest_d2 = recent['d2'].iloc[-1]
        prev_d2 = recent['d2'].loc[prev_low_idx]
        if latest_price < recent['price_smooth'].iloc[-6:-1].mean() and latest_d2 > prev_d2:
            return True
    return False


def generate_signal(df_result: pd.DataFrame, eps: float = 0.01) -> dict:
    if len(df_result) < 3:
        return {
            'signal': '观望', 'strength': '数据不足，无法判断',
            'action': '等待更多数据', 'd1': 0, 'd2': 0, 'd3': 0,
            'date': df_result['date'].iloc[-1] if len(df_result) > 0 else ''
        }
    latest = df_result.iloc[-1]
    d1_sign = sign(latest['d1'], eps)
    d2_sign = sign(latest['d2'], eps)
    d3_sign = sign(latest['d3'], eps)
    signal = '观望'
    strength = ''
    action = ''

    top_div = check_top_divergence(df_result)
    bottom_div = check_bottom_divergence(df_result)

    if d1_sign == 1 and d2_sign == 1 and d3_sign >= 0:
        signal = '买入'
        strength = '强势加速上涨'
        action = '可加仓'
    elif d1_sign == 1 and d2_sign == 1 and d3_sign == -1:
        signal = '观望'
        strength = '加速衰竭，动能即将见顶'
        action = '谨慎持有，注意减仓时机'
    elif d1_sign == 1 and d2_sign == -1 and d3_sign == -1:
        signal = '卖出'
        strength = '上涨减速且加速度加快下降（强烈见顶）'
        action = '建议减仓'
    elif d1_sign == 1 and d2_sign == -1 and d3_sign >= 0:
        signal = '持有'
        strength = '上涨减速但未衰竭'
        action = '继续持有，观察后续走势'
    elif d1_sign == -1 and d2_sign == -1 and d3_sign <= 0:
        signal = '卖出'
        strength = '强势加速下跌'
        action = '建议止损离场'
    elif d1_sign == -1 and d2_sign == -1 and d3_sign == 1:
        signal = '观望'
        strength = '下跌加速衰竭，动能即将见底'
        action = '密切关注，准备抄底'
    elif d1_sign == -1 and d2_sign == 1 and d3_sign == 1:
        signal = '买入'
        strength = '下跌减速且加速度加快上升（强烈见底）'
        action = '可分批抄底'
    elif d1_sign == -1 and d2_sign == 1 and d3_sign <= 0:
        signal = '持有'
        strength = '下跌减速但未确认反转'
        action = '暂持观察，不宜加仓'
    elif d1_sign == 0 and d2_sign == 1:
        signal = '买入'
        strength = '震荡偏多'
        action = '轻仓试探'
    elif d1_sign == 0 and d2_sign == -1:
        signal = '卖出'
        strength = '震荡偏空'
        action = '减仓避险'
    elif d1_sign == 0 and d2_sign == 0:
        signal = '观望'
        strength = '横盘震荡'
        action = '不动，等待方向选择'
    else:
        signal = '观望'
        strength = '信号不明确'
        action = '保持观望'

    if top_div:
        if signal in ('持有', '观望'):
            signal = '卖出'
            strength += '（顶背离加强）'
            action = '顶背离信号，建议减仓'
        else:
            strength += '（顶背离警告）'

    if bottom_div:
        if signal in ('持有', '观望'):
            signal = '买入'
            strength += '（底背离加强）'
            action = '底背离信号，可分批建仓'
        else:
            strength += '（底背离警告）'

    prev = df_result.iloc[-2] if len(df_result) >= 2 else latest
    return {
        'signal': signal,
        'strength': strength,
        'action': action,
        'd1': round(float(latest['d1']), 4),
        'd2': round(float(latest['d2']), 4),
        'd3': round(float(latest['d3']), 4),
        'date': str(latest['date']),
        'close': round(float(latest['close']), 2),
        'prev_d1': round(float(prev['d1']), 4),
        'prev_d2': round(float(prev['d2']), 4),
        'prev_d3': round(float(prev['d3']), 4),
    }
