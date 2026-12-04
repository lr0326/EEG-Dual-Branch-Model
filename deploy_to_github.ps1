# GitHub 部署脚本 (PowerShell)
# 仓库: https://github.com/lr0326/EEG-Dual-Branch-Model.git

Write-Host "===== Dual-Branch-Net GitHub 部署 =====" -ForegroundColor Green
Write-Host ""

# 检查Git是否安装
$gitCmd = Get-Command git -ErrorAction SilentlyContinue
if (-not $gitCmd) {
    Write-Host "错误: 未找到Git命令" -ForegroundColor Red
    Write-Host "请先安装Git: https://git-scm.com/download/win" -ForegroundColor Yellow
    Write-Host "安装后重新运行此脚本" -ForegroundColor Yellow
    exit 1
}

Write-Host "Git 版本: $(git --version)" -ForegroundColor Cyan
Write-Host ""

# 切换到项目目录
$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectDir

# 1. 初始化 Git 仓库
Write-Host "步骤 1: 初始化 Git 仓库..." -ForegroundColor Yellow
if (Test-Path ".git") {
    Write-Host "Git 仓库已存在，跳过初始化" -ForegroundColor Gray
} else {
    git init
    Write-Host "✓ Git 仓库已初始化" -ForegroundColor Green
}

# 2. 添加所有文件
Write-Host "`n步骤 2: 添加文件到暂存区..." -ForegroundColor Yellow
git add .
Write-Host "✓ 文件已添加到暂存区" -ForegroundColor Green

# 显示待提交文件数
$status = git status --short
$fileCount = ($status | Measure-Object).Count
Write-Host "待提交文件数: $fileCount" -ForegroundColor Cyan

# 3. 创建初始提交
Write-Host "`n步骤 3: 创建初始提交..." -ForegroundColor Yellow
$commitMessage = @"
Initial commit: EEG Dual-Branch seizure prediction model

- Dual_Branch_Net V8 architecture with temporal and spectral branches
- CHB-MIT (18 patients, 80 folds) and HUANHU (6 patients, 26 folds) datasets
- Comparison models: LMA-EEGNet, Three-tower Transformer, TA-STS-ConvNet, STS-HGCN-AL
- Nested cross-validation with patient-specific models
- Complete preprocessing pipeline and evaluation metrics
- All local paths sanitized for open source release
"@

git commit -m $commitMessage
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ 初始提交已创建" -ForegroundColor Green
} else {
    Write-Host "提交失败或无更改" -ForegroundColor Red
}

# 4. 设置主分支名称
Write-Host "`n步骤 4: 设置主分支为 main..." -ForegroundColor Yellow
git branch -M main
Write-Host "✓ 主分支已设置为 main" -ForegroundColor Green

# 5. 添加远程仓库
Write-Host "`n步骤 5: 添加远程仓库..." -ForegroundColor Yellow
$remoteUrl = "https://github.com/lr0326/EEG-Dual-Branch-Model.git"
$existingRemote = git remote get-url origin 2>$null

if ($existingRemote) {
    Write-Host "远程仓库已存在: $existingRemote" -ForegroundColor Gray
    if ($existingRemote -ne $remoteUrl) {
        Write-Host "更新远程仓库URL..." -ForegroundColor Yellow
        git remote set-url origin $remoteUrl
    }
} else {
    git remote add origin $remoteUrl
    Write-Host "✓ 远程仓库已添加" -ForegroundColor Green
}

# 6. 推送到 GitHub
Write-Host "`n步骤 6: 推送到 GitHub..." -ForegroundColor Yellow
Write-Host "即将推送到: $remoteUrl" -ForegroundColor Cyan
Write-Host "如果仓库不为空，可能需要使用 --force 参数" -ForegroundColor Yellow
Write-Host ""

$confirm = Read-Host "确认推送到GitHub? (y/n)"
if ($confirm -eq 'y' -or $confirm -eq 'Y') {
    Write-Host "正在推送..." -ForegroundColor Yellow
    git push -u origin main

    if ($LASTEXITCODE -eq 0) {
        Write-Host ""
        Write-Host "===== 部署成功! =====" -ForegroundColor Green
        Write-Host "仓库地址: https://github.com/lr0326/EEG-Dual-Branch-Model" -ForegroundColor Cyan
    } else {
        Write-Host ""
        Write-Host "推送失败!" -ForegroundColor Red
        Write-Host "可能的原因:" -ForegroundColor Yellow
        Write-Host "1. 远程仓库不为空，需要先pull或使用 git push -f origin main (强制推送)" -ForegroundColor Gray
        Write-Host "2. 需要GitHub身份验证，请配置SSH密钥或Personal Access Token" -ForegroundColor Gray
        Write-Host "3. 网络连接问题" -ForegroundColor Gray
    }
} else {
    Write-Host "已取消推送" -ForegroundColor Yellow
}

Write-Host "`n提示: 如需强制推送(覆盖远程仓库)，请运行:" -ForegroundColor Yellow
Write-Host "git push -f origin main" -ForegroundColor Cyan
