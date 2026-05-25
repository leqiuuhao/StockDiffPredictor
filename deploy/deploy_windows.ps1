# ============================================================================
# StockDiffPredictor — Windows Server ECS 部署脚本
# 在 ECS Windows Server 上以管理员身份运行 PowerShell 执行
# ============================================================================

Write-Host "========================================" -ForegroundColor Cyan
Write-Host " StockDiffPredictor — Windows ECS 部署" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan

# ── 配置项 ──────────────────────────────────────────────────
$APP_DIR = "C:\StockPredictor"
$PORT = 8501
$PYTHON_VERSION = "3.11.9"

# ── 1. 安装 Python ─────────────────────────────────────────
Write-Host "[1/5] 检查 Python..." -ForegroundColor Yellow

$pythonInstalled = $false
try {
    $pyVersion = python --version 2>&1
    if ($pyVersion -match "3\.(1[0-9]|[10])") {
        Write-Host "  ✅ 已安装 Python: $pyVersion" -ForegroundColor Green
        $pythonInstalled = $true
    }
} catch {}

if (-not $pythonInstalled) {
    Write-Host "  ⏳ 下载 Python $PYTHON_VERSION ..." -ForegroundColor Yellow
    $pythonUrl = "https://www.python.org/ftp/python/$PYTHON_VERSION/python-$PYTHON_VERSION-amd64.exe"
    $installer = "$env:TEMP\python-installer.exe"
    Invoke-WebRequest -Uri $pythonUrl -OutFile $installer -UseBasicParsing

    Write-Host "  ⏳ 安装 Python（静默安装，添加到 PATH）..." -ForegroundColor Yellow
    Start-Process -Wait -FilePath $installer -ArgumentList "/quiet InstallAllUsers=1 PrependPath=1 Include_test=0"
    Remove-Item $installer -Force

    # 刷新 PATH
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path","User")
    Write-Host "  ✅ Python 安装完成" -ForegroundColor Green
}

# ── 2. 复制项目文件 ────────────────────────────────────────
Write-Host "[2/5] 复制项目文件到 $APP_DIR ..." -ForegroundColor Yellow

# 如果脚本在项目目录中运行，直接复制
$scriptPath = Split-Path -Parent $MyInvocation.MyCommand.Definition
$projectRoot = Split-Path -Parent $scriptPath

if (Test-Path "$projectRoot\app.py") {
    # 移除旧的
    if (Test-Path $APP_DIR) {
        Remove-Item -Recurse -Force "$APP_DIR\*" -ErrorAction SilentlyContinue
    } else {
        New-Item -ItemType Directory -Path $APP_DIR -Force | Out-Null
    }

    # 复制文件，排除不需要的
    $exclude = @("__pycache__", "*.pyc", "*.db-shm", "*.db-wal", "streamlit_*.log", "*.bat", ".git", "deploy", "README.md", "股票预测.txt", "增加功能.txt")
    Get-ChildItem -Path $projectRoot -Exclude $exclude | Copy-Item -Destination $APP_DIR -Recurse -Force
    Write-Host "  ✅ 项目文件已复制" -ForegroundColor Green
} else {
    Write-Host "  ⚠️ 未找到项目文件，请手动将项目复制到 $APP_DIR" -ForegroundColor Yellow
}

# ── 3. 安装 Python 依赖 ────────────────────────────────────
Write-Host "[3/5] 安装 Python 依赖..." -ForegroundColor Yellow
Set-Location $APP_DIR

# 升级 pip
python -m pip install --upgrade pip -q

# 安装 requirements
pip install -r requirements.txt -q
Write-Host "  ✅ 依赖安装完成" -ForegroundColor Green

# ── 4. 配置 Windows 防火墙 ──────────────────────────────────
Write-Host "[4/5] 配置防火墙放行端口 $PORT ..." -ForegroundColor Yellow
try {
    New-NetFirewallRule -DisplayName "StockPredictor-Port$PORT" `
        -Direction Inbound -Protocol TCP -LocalPort $PORT `
        -Action Allow -ErrorAction SilentlyContinue | Out-Null
    Write-Host "  ✅ 防火墙规则已添加" -ForegroundColor Green
} catch {
    Write-Host "  ⚠️ 防火墙配置失败，请在控制台手动放行端口 $PORT" -ForegroundColor Yellow
}

# ── 5. 创建 Windows 服务（使用 NSSM）───────────────────────
Write-Host "[5/5] 配置 Windows 服务（开机自启）..." -ForegroundColor Yellow

$nssmPath = "$APP_DIR\nssm.exe"
if (-not (Test-Path $nssmPath)) {
    Write-Host "  ⏳ 下载 NSSM（Non-Sucking Service Manager）..." -ForegroundColor Yellow
    $nssmUrl = "https://nssm.cc/release/nssm-2.24.zip"
    $zipPath = "$env:TEMP\nssm.zip"
    Invoke-WebRequest -Uri $nssmUrl -OutFile $zipPath -UseBasicParsing
    Expand-Archive -Path $zipPath -DestinationPath "$env:TEMP\nssm" -Force
    Copy-Item "$env:TEMP\nssm\nssm-2.24\win64\nssm.exe" $nssmPath -Force
    Remove-Item $zipPath -Force
    Remove-Item -Recurse -Force "$env:TEMP\nssm"
}

# 如果服务已存在则先删除
$service = Get-Service -Name "StockPredictor" -ErrorAction SilentlyContinue
if ($service) {
    & $nssmPath stop StockPredictor 2>&1 | Out-Null
    & $nssmPath remove StockPredictor confirm 2>&1 | Out-Null
    Start-Sleep -Seconds 2
}

# 创建新服务
& $nssmPath install StockPredictor "python" "$APP_DIR\app.py" 2>&1 | Out-Null
& $nssmPath set StockPredictor AppDirectory $APP_DIR 2>&1 | Out-Null
& $nssmPath set StockPredictor AppParameters "-m streamlit run app.py --server.port=$PORT --server.address=0.0.0.0" 2>&1 | Out-Null
& $nssmPath set StockPredictor DisplayName "StockDiffPredictor" 2>&1 | Out-Null
& $nssmPath set StockPredictor Description "股票差分预测系统（Streamlit）" 2>&1 | Out-Null
& $nssmPath set StockPredictor Start SERVICE_AUTO_START 2>&1 | Out-Null
& $nssmPath set StockPredictor AppStdout "$APP_DIR\streamlit_stdout.log" 2>&1 | Out-Null
& $nssmPath set StockPredictor AppStderr "$APP_DIR\streamlit_stderr.log" 2>&1 | Out-Null
& $nssmPath set StockPredictor AppEnvironmentExtra "TZ=Asia/Shanghai" 2>&1 | Out-Null

# 启动服务
& $nssmPath start StockPredictor 2>&1 | Out-Null
Start-Sleep -Seconds 3

Write-Host "  ✅ Windows 服务已创建并启动" -ForegroundColor Green

# ── 完成 ────────────────────────────────────────────────────
$publicIp = "（请在阿里云控制台查看 ECS 公网 IP）"
try {
    $publicIp = (Invoke-WebRequest -Uri "http://100.100.100.200/latest/meta-data/public-ipv4" -UseBasicParsing -TimeoutSec 5).Content
} catch {}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host " ✅ 部署完成！" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "公网 IP: $publicIp" -ForegroundColor White
Write-Host "访问地址: http://${publicIp}:$PORT" -ForegroundColor White
Write-Host ""
Write-Host "管理命令（管理员 PowerShell）：" -ForegroundColor Yellow
Write-Host "  nssm restart StockPredictor        # 重启服务" -ForegroundColor Gray
Write-Host "  nssm stop StockPredictor           # 停止服务" -ForegroundColor Gray
Write-Host "  nssm status StockPredictor         # 查看状态" -ForegroundColor Gray
Write-Host "  Get-Content $APP_DIR\streamlit_stdout.log -Tail 30  # 查看日志" -ForegroundColor Gray
Write-Host "  Get-Content $APP_DIR\streamlit_stderr.log -Tail 30  # 查看错误日志" -ForegroundColor Gray
Write-Host ""
Write-Host "⚠️ 重要：" -ForegroundColor Red
Write-Host "  1. 在阿里云安全组入方向放行 TCP $PORT 端口" -ForegroundColor Red
Write-Host "  2. 访问 http://${publicIp}:${PORT} 即可使用" -ForegroundColor Red
Write-Host ""
Write-Host "提示：如果不想用端口号，可在 ECS 控制台给公网 IP 映射 80->$PORT（NAT 网关）" -ForegroundColor Yellow
