"""
StockDiffPredictor — 集中配置文件

通过环境变量可覆盖以下所有配置项，无需修改代码即可部署。
"""

import os

# ── 数据库 ───────────────────────────────────────────────────
# SQLite 数据库文件路径（相对于项目根目录）
DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    os.getenv("STOCK_DB_PATH", "stock_cache.db")
)

# ── 密码安全 ─────────────────────────────────────────────────
# PBKDF2 盐值（可通过环境变量自定义）
PASSWORD_SALT = os.getenv("STOCK_PASSWORD_SALT", "stock_diff_salt_2024").encode("utf-8")
PASSWORD_ITERATIONS = 100000

# ── 数据缓存 ─────────────────────────────────────────────────
# K线数据缓存有效期（小时）
CACHE_MAX_AGE_HOURS = int(os.getenv("STOCK_CACHE_HOURS", "4"))

# ── 导数计算 ─────────────────────────────────────────────────
# 默认平滑方法：'ema' 或 'sg'
DEFAULT_SMOOTH_METHOD = os.getenv("STOCK_SMOOTH_METHOD", "ema")
DEFAULT_SMOOTH_PERIOD = int(os.getenv("STOCK_SMOOTH_PERIOD", "12"))
DEFAULT_EPS = float(os.getenv("STOCK_EPS", "0.01"))
DEFAULT_DAYS = int(os.getenv("STOCK_DAYS", "200"))

# ── 请求配置 ─────────────────────────────────────────────────
REQUEST_TIMEOUT = int(os.getenv("STOCK_REQUEST_TIMEOUT", "15"))
