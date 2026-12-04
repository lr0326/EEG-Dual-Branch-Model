#!/bin/bash
# GitHub 部署脚本
# 仓库: https://github.com/lr0326/EEG-Dual-Branch-Model.git

echo "===== Dual-Branch-Net GitHub 部署 ====="
echo ""

# 1. 初始化 Git 仓库
echo "步骤 1: 初始化 Git 仓库..."
git init

# 2. 添加所有文件
echo "步骤 2: 添加文件到暂存区..."
git add .

# 3. 创建初始提交
echo "步骤 3: 创建初始提交..."
git commit -m "Initial commit: EEG Dual-Branch seizure prediction model

- Dual_Branch_Net V8 architecture with temporal and spectral branches
- CHB-MIT (18 patients, 80 folds) and HUANHU (6 patients, 26 folds) datasets
- Comparison models: LMA-EEGNet, Three-tower Transformer, TA-STS-ConvNet, STS-HGCN-AL
- Nested cross-validation with patient-specific models
- Complete preprocessing pipeline and evaluation metrics
- All local paths sanitized for open source release"

# 4. 设置主分支名称
echo "步骤 4: 设置主分支为 main..."
git branch -M main

# 5. 添加远程仓库
echo "步骤 5: 添加远程仓库..."
git remote add origin https://github.com/lr0326/EEG-Dual-Branch-Model.git

# 6. 推送到 GitHub
echo "步骤 6: 推送到 GitHub..."
git push -u origin main

echo ""
echo "===== 部署完成! ====="
echo "仓库地址: https://github.com/lr0326/EEG-Dual-Branch-Model"
