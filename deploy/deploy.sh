#!/bin/bash
# =============================================================================
# StockDiffPredictor — 阿里云 ECS 一键部署脚本
# 适用系统：Alibaba Cloud Linux 3 / CentOS 7+ / Ubuntu 20.04+
# 用法：
#   chmod +x deploy.sh
#   sudo ./deploy.sh
# =============================================================================

set -euo pipefail

REPO_DIR="/opt/stock-predictor"
PROJECT_SOURCE="$(cd "$(dirname "$0")/.." && pwd)"

echo "========================================"
echo " StockDiffPredictor — ECS 部署"
echo "========================================"

# ── 1. 安装依赖 ──────────────────────────────────────────────
install_deps() {
    echo "[1/6] 安装系统依赖..."

    if command -v apt-get &>/dev/null; then
        # Debian / Ubuntu
        apt-get update -qq
        apt-get install -y -qq curl git docker.io docker-compose-v2 nginx certbot python3-certbot-nginx
        systemctl enable --now docker
    elif command -v yum &>/dev/null; then
        # CentOS / Alibaba Cloud Linux
        yum install -y -q curl git nginx
        # 安装 Docker
        if ! command -v docker &>/dev/null; then
            curl -fsSL https://get.docker.com | bash
        fi
        systemctl enable --now docker
        # 安装 docker-compose 插件
        if ! docker compose version &>/dev/null; then
            DOCKER_CONFIG=${DOCKER_CONFIG:-/usr/local/lib/docker/cli-plugins}
            mkdir -p "$DOCKER_CONFIG"
            curl -SL "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o "$DOCKER_CONFIG/docker-compose"
            chmod +x "$DOCKER_CONFIG/docker-compose"
        fi
    else
        echo "⚠️ 无法识别包管理器，请手动安装 docker + docker-compose + nginx"
    fi
}

# ── 2. 复制项目文件 ──────────────────────────────────────────
copy_project() {
    echo "[2/6] 复制项目文件到 $REPO_DIR ..."
    mkdir -p "$REPO_DIR"
    # 排除不需要的文件
    rsync -av --exclude='__pycache__' \
              --exclude='*.pyc' \
              --exclude='*.db-shm' \
              --exclude='*.db-wal' \
              --exclude='streamlit_*.log' \
              --exclude='*.bat' \
              --exclude='.git' \
              --exclude='deploy/' \
              "$PROJECT_SOURCE/" "$REPO_DIR/"
    echo "项目文件已复制到 $REPO_DIR"
}

# ── 3. 构建并启动 Docker 容器 ────────────────────────────────
build_and_run() {
    echo "[3/6] 构建 Docker 镜像（首次可能较慢）..."
    cd "$REPO_DIR"

    # 使用项目根目录的 Dockerfile 直接构建
    docker build -t stock-predictor:latest .

    echo "[4/6] 停止旧容器（如果有）..."
    docker rm -f stock-predictor 2>/dev/null || true

    echo "[5/6] 启动容器..."
    docker run -d \
        --name stock-predictor \
        --restart unless-stopped \
        -p 8501:8501 \
        -v stock-predictor-data:/app/stock_cache.db \
        -e TZ=Asia/Shanghai \
        -e STOCK_CACHE_HOURS=4 \
        -e STOCK_PASSWORD_SALT=ecs_deploy_salt_$(date +%s) \
        stock-predictor:latest

    echo "✅ 容器已启动，监听端口 8501"
}

# ── 4. 配置 Nginx 反向代理（可选）────────────────────────────
setup_nginx() {
    echo "[6/6] 配置 Nginx 反向代理..."

    # 检测是否有公网域名（通过环境变量 DOMAIN 传入）
    DOMAIN="${DOMAIN:-}"
    if [ -z "$DOMAIN" ]; then
        # 无域名则使用 IP 配置
        cat > /etc/nginx/conf.d/stock-predictor.conf << 'NGINX_IP'
server {
    listen 80;
    server_name _;

    client_max_body_size 10m;
    proxy_read_timeout 60s;
    proxy_send_timeout 60s;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }

    # Streamlit 需要的 WebSocket 端点
    location /_stcore/stream {
        proxy_pass http://127.0.0.1:8501/_stcore/stream;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
    }
}
NGINX_IP
    else
        # 有域名，配置 Let's Encrypt SSL
        cat > /etc/nginx/conf.d/stock-predictor.conf << NGINX_DOMAIN
server {
    listen 80;
    server_name ${DOMAIN};

    client_max_body_size 10m;

    location / {
        proxy_pass http://127.0.0.1:8501;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
    }

    location /_stcore/stream {
        proxy_pass http://127.0.0.1:8501/_stcore/stream;
        proxy_http_version 1.1;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_read_timeout 86400s;
        proxy_send_timeout 86400s;
    }
}
NGINX_DOMAIN
        echo "域名配置已写入，稍后可执行 certbot --nginx -d ${DOMAIN} 获取 SSL 证书"
    fi

    # 移除 default 配置避免冲突
    rm -f /etc/nginx/conf.d/default.conf /etc/nginx/sites-enabled/default 2>/dev/null || true

    nginx -t && systemctl reload nginx
    echo "✅ Nginx 配置完成"
}

# ── 5. 防火墙配置 ────────────────────────────────────────────
setup_firewall() {
    echo "配置安全组规则..."
    echo "请在阿里云 ECS 控制台 → 安全组 → 入方向 添加以下规则："
    echo "  - 协议: TCP  端口: 80    来源: 0.0.0.0/0   (HTTP)"
    echo "  - 协议: TCP  端口: 443   来源: 0.0.0.0/0   (HTTPS, 配置域名后)"
    echo ""
    echo "如果直接使用 8501 端口访问（不推荐），还需放行："
    echo "  - 协议: TCP  端口: 8501  来源: 0.0.0.0/0"
}

# ── 主流程 ────────────────────────────────────────────────────
main() {
    install_deps
    copy_project
    build_and_run
    setup_nginx
    setup_firewall

    echo ""
    echo "========================================"
    echo " ✅ 部署完成！"
    echo "========================================"
    PUBLIC_IP=$(curl -s http://100.100.100.200/latest/meta-data/public-ipv4 2>/dev/null || echo "未知")
    echo "公网 IP: $PUBLIC_IP"
    echo ""
    echo "访问地址: http://${PUBLIC_IP}"
    echo "（如果配置了域名：https://${DOMAIN:-your-domain.com}）"
    echo ""
    echo "管理命令："
    echo "  docker logs -f stock-predictor          # 查看日志"
    echo "  docker restart stock-predictor          # 重启服务"
    echo "  docker stop stock-predictor             # 停止服务"
    echo "  cd $REPO_DIR && docker build -t stock-predictor:latest . && docker rm -f stock-predictor && docker run -d ...  # 更新"
    echo ""
    echo "⚠️ 记得在阿里云安全组放行 80 (和 443) 端口！"
}

main "$@"
