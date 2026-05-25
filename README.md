# StockDiffPredictor — 基于微分原理的股票买卖建议系统

## 项目简介

通过对平滑后的股票价格曲线求一阶、二阶、三阶导数，识别价格变化的方向、加速度和动能衰竭，给出**买入 / 卖出 / 持有 / 观望**的明确交易建议。

- **技术栈**：Python + Streamlit + SQLite
- **数据源**：新浪财经 API、腾讯财经 API（yfinance 兜底）
- **支持市场**：A股（深市/沪市）、港股
- **用户功能**：注册登录、自选股管理、预测历史、实时行情卡片

---

## 项目结构

```
Trae_YC/
├── app.py                        # Streamlit 前端主入口（UI + 交互逻辑）
├── core.py                       # 核心业务逻辑（数据获取、导数计算、信号生成、数据库操作）
├── requirements.txt              # Python 依赖清单
├── 启动StockDiffPredictor.bat     # Windows 一键启动脚本
├── README.md                     # 项目文档
├── Dockerfile                    # Docker 部署配置
├── stock_cache.db                # SQLite 数据库文件（自动创建）
├── config.py                     # 配置文件（支持环境变量覆盖）
├── test_derivatives.py           # 导数计算单元测试
├── 增加功能.txt                   # 用户管理功能需求文档
└── 股票预测.txt                   # 原始需求文档
```

---

## 快速开始

### 1. 环境要求

- Python 3.10+
- 无需外部数据库（SQLite 内置）
- Windows / macOS / Linux（无需额外数据库）

### 2. 初始化数据库

**无需手动操作**。首次运行应用时 `init_db()` 会在项目根目录自动创建 `stock_cache.db`（SQLite 文件），并初始化所需的所有表。

```sql
-- SQLite 自动创建的表结构（仅供参考，无需手动执行）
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
    signal TEXT, strength TEXT, action TEXT,
    d1 REAL DEFAULT 0, d2 REAL DEFAULT 0, d3 REAL DEFAULT 0,
    close REAL DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS stock_data (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    open REAL DEFAULT 0, high REAL DEFAULT 0,
    low REAL DEFAULT 0, close REAL DEFAULT 0,
    volume REAL DEFAULT 0, updated_at TEXT,
    PRIMARY KEY (code, date)
);
CREATE TABLE IF NOT EXISTS signals (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    signal TEXT, strength TEXT, action TEXT,
    d1 REAL DEFAULT 0, d2 REAL DEFAULT 0, d3 REAL DEFAULT 0,
    updated_at TEXT,
    PRIMARY KEY (code, date)
);
```### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 启动应用

双击 `启动StockDiffPredictor.bat`，或在终端执行：

```bash
streamlit run app.py --server.port=8501
```

浏览器访问 `http://localhost:8501`

---

## 功能模块详解

### 一、股票预测引擎（core.py）

#### 1. 数据获取 `get_stock_data(code, days)`
- 根据股票代码自动识别市场（A股/港股）
- 优先从 SQLite 缓存读取（4小时有效期）
- 缓存未命中时：新浪财经 API → 腾讯财经 API → yfinance 兜底
- 获取成功后写入 SQLite 缓存

#### 2. 价格平滑 `smooth_price(series, method, period)`
- 支持 EMA（指数加权移动平均）和 S-G（Savitzky-Golay 滤波）两种方法
- 自动检测并修正跳空噪音（单日涨跌幅 > 20% 的异常值）

#### 3. 导数计算 `calculate_derivatives(df, smooth_method, smooth_period, eps)`
- 对平滑价格求一阶差分（d1 / 速度）
- 对 d1 求差分得到 d2（二阶导数 / 加速度）
- 对 d2 求差分得到 d3（三阶导数 / 加加速度）
- eps 阈值过滤：绝对值小于 eps 的导数值置零

#### 4. 信号生成 `generate_signal(df_result, eps)`
基于 d1/d2/d3 的符号组合判断买卖信号：

| d1 (速度) | d2 (加速度) | d3 (加加速度) | 信号 | 含义 |
|-----------|------------|-------------|------|------|
| + | + | ≥0 | 买入 | 强势加速上涨 |
| + | + | <0 | 观望 | 加速衰竭，动能见顶 |
| + | - | <0 | 卖出 | 上涨减速+加速下降（强烈见顶） |
| + | - | ≥0 | 持有 | 上涨减速但未衰竭 |
| - | - | ≤0 | 卖出 | 强势加速下跌 |
| - | - | >0 | 观望 | 下跌加速衰竭，动能见底 |
| - | + | >0 | 买入 | 下跌减速+加速上升（强烈见底） |
| - | + | ≤0 | 持有 | 下跌减速但未确认反转 |
| 0 | + | — | 买入 | 震荡偏多 |
| 0 | - | — | 卖出 | 震荡偏空 |
| 0 | 0 | — | 观望 | 横盘震荡 |

额外检测顶背离和底背离信号以加强判断。

#### 5. 实时行情 `get_stock_quote(code)`
- 通过腾讯财经 88 字段接口获取实时行情
- 包含：当前价、涨跌幅、今开/昨收/最高/最低、涨停/跌停
- 成交量（万手）、成交额（亿元）、换手率、振幅
- 市盈率（动态/静态/TTM）、总市值、流通市值

### 二、用户管理系统（core.py）

#### 1. 密码安全
- 使用 PBKDF2-HMAC-SHA256 算法哈希存储（10万次迭代 + 固定盐值）
- 明文密码从不存储

#### 2. 用户注册 `register_user(username, password)`
- 用户名：2-32 个字符，唯一约束
- 密码：最少 6 位
- 返回 `(是否成功, 用户ID或错误信息)`

#### 3. 用户登录 `login_user(username, password)`
- 验证用户名和密码哈希
- 返回 `(是否成功, 用户ID, 用户名)`

#### 4. 修改密码 `change_user_password(user_id, old_password, new_password)`
- 先验证原密码，再更新为新密码哈希

### 三、自选股管理（core.py）

| 函数 | 说明 |
|------|------|
| `add_to_watchlist(user_id, stock_code, stock_name)` | 添加自选股（联合唯一约束防重复） |
| `remove_from_watchlist(user_id, stock_code)` | 删除自选股 |
| `get_watchlist(user_id)` | 获取自选股列表（按添加时间倒序） |
| `is_in_watchlist(user_id, stock_code)` | 检查股票是否已收藏 |

### 四、预测历史（core.py）

| 函数 | 说明 |
|------|------|
| `save_prediction_to_db(user_id, code, stock_name, signal_info)` | 保存预测结果（含信号、导数、价格） |
| `get_predictions(user_id, limit)` | 获取用户预测历史（按时间倒序，限条数） |

### 五、前端界面（app.py — Streamlit）

#### 1. 侧边栏
- **未登录**：显示登录/注册 Tab 切换
- **已登录**：显示用户名、自选股按钮、退出按钮、修改密码面板
- **自选股列表**：点击股票名自动触发预测，点击 ✕ 删除
- **股票代码输入** + 分析参数（天数、平滑方法、周期、阈值）
- **自动刷新行情**复选框（10秒间隔）

#### 2. 主内容区（预测结果）
- **实时行情卡片**：当前价、涨跌幅、详细行情数据表（含更新时间戳）
- **关键指标行**：最新价、20日最高/最低、成交量、振幅
- **信号卡片**：彩色大号信号文字（买入绿/卖出红/持有黄/观望灰）
- **导数解读**：自然语言解释 d1/d2/d3 含义
- **近期表现**：1日/5日/10日/20日涨跌幅、波动率
- **可视化图表**：4行子图 —— K线+均线+平滑价、d1/d2/d3 柱状图
- **原始数据表格**：最近 20 条平滑价和导数数据
- **近期信号历史**：数据库中该股票的历史信号记录
- **自选股操作**：加入自选/已收藏按钮 + 再次预测按钮
- **我的预测历史**：登录用户的个人预测记录

---

## 数据库配置

所有配置集中在项目根目录的 `config.py` 中，可通过环境变量覆盖：

| 环境变量 | 说明 | 默认值 |
|---------|------|--------|
| `STOCK_DB_PATH` | SQLite 数据库文件路径 | `stock_cache.db` |
| `STOCK_PASSWORD_SALT` | 密码哈希盐值 | `stock_diff_salt_2024` |
| `STOCK_CACHE_HOURS` | 数据缓存有效期（小时） | `4` |
| `STOCK_SMOOTH_METHOD` | 默认平滑方法（ema/sg） | `ema` |
| `STOCK_SMOOTH_PERIOD` | 默认平滑周期 | `12` |
| `STOCK_EPS` | 导数阈值 | `0.01` |

数据库文件在项目根目录自动创建，**无需手动配置**。

---

---

## 依赖清单（requirements.txt）

| 包 | 版本 | 用途 |
|----|------|------|
| streamlit | ≥1.28.0 | Web 前端框架 |
| pandas | ≥2.0.0 | 数据处理和分析 |
| numpy | ≥1.24.0 | 数值计算 |
| plotly | ≥5.15.0 | 交互式K线图和导数柱状图 |
| scipy | ≥1.10.0 | Savitzky-Golay 滤波平滑 |
| sqlite3 | 内置 | 轻量级文件数据库（Python 内置模块） |
| yfinance | ≥0.2.30 | 美股/港股数据兜底 |
| requests | ≥2.31.0 | HTTP 请求（新浪/腾讯 API） |

---

## 运行测试

### 核心功能测试
```bash
python test_derivatives.py
```

### 用户管理功能测试
```bash
python -c "
from core import init_db, register_user, login_user, add_to_watchlist, save_prediction_to_db, get_predictions
init_db()
ok, uid = register_user('test', '123456')
print('注册:', ok, uid)
ok, uid, name = login_user('test', '123456')
print('登录:', ok, name)
ok, msg = add_to_watchlist(int(uid), '000001', '平安银行')
print('加自选:', ok, msg)
"
```

### 行情获取测试
```bash
python -c "
from core import get_stock_quote, get_stock_name
q = get_stock_quote('000001')
print('名称:', get_stock_name('000001'))
print('价格:', q['price'], '涨跌幅:', q['change_pct'], '%')
print('成交额:', q['amount'], '成交量:', q['volume'])
"
```

---

## 注意事项

1. **无需外部数据库**，所有数据存储在项目根目录的 `stock_cache.db` 文件中
2. 股票数据有 4 小时缓存，如需最新数据请等待缓存过期或手动清除 `stock_data` 表
3. 所有用户数据持久化在 SQLite 中，重启不丢失
4. 港股代码格式：数字 + `.HK`（如 `0700.HK`）
5. A股代码格式：6位数字（如 `000001`）或带后缀（如 `000001.SZ`）
