#!/bin/bash
# ===========================================
# Multi-Agent RAG System 环境初始化脚本
# ===========================================

set -e

echo "🚀 初始化 Multi-Agent RAG System 环境..."

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 检查 conda 是否安装
if ! command -v conda &> /dev/null; then
    echo -e "${RED}错误: conda 未安装，请先安装 Anaconda 或 Miniconda${NC}"
    exit 1
fi

# 创建 conda 环境
echo -e "${YELLOW}步骤 1/4: 创建 conda 环境...${NC}"
if conda env list | grep -q "multi_agent"; then
    echo -e "${GREEN}环境 multi_agent 已存在，跳过创建${NC}"
else
    conda create -n multi_agent python=3.11 -y
    echo -e "${GREEN}✓ conda 环境创建成功${NC}"
fi

# 激活环境
echo -e "${YELLOW}步骤 2/4: 激活环境并安装依赖...${NC}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate multi_agent

# 安装 Python 依赖
pip install -r requirements.txt
echo -e "${GREEN}✓ Python 依赖安装完成${NC}"

# 创建数据目录
echo -e "${YELLOW}步骤 3/4: 创建数据目录...${NC}"
mkdir -p data/chroma
mkdir -p logs
echo -e "${GREEN}✓ 数据目录创建完成${NC}"

# 创建 .env 文件
echo -e "${YELLOW}步骤 4/4: 配置环境变量...${NC}"
if [ -f ".env" ]; then
    echo -e "${GREEN}.env 文件已存在，跳过${NC}"
else
    cp .env.example .env
    echo -e "${GREEN}✓ 已创建 .env 文件，请填写 API Key${NC}"
fi

echo ""
echo -e "${GREEN}=====================================${NC}"
echo -e "${GREEN}✅ 环境初始化完成！${NC}"
echo -e "${GREEN}=====================================${NC}"
echo ""
echo "下一步操作："
echo "1. 编辑 .env 文件，填写你的 API Key"
echo "2. 激活环境: conda activate multi_agent"
echo "3. 启动后端: python -m uvicorn backend.main:app --reload"
echo ""
