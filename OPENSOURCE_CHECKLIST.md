# 开源准备检查清单

## ✅ 已完成的清理工作

### 1. 路径清理
- [x] 已清理 140 个 JSON 配置文件中的本地绝对路径
- [x] Python 代码中无硬编码绝对路径
- [x] 所有路径已转换为相对路径或占位符
  - `<PROJECT_ROOT>\...` → 相对路径
  - `<DATA_ROOT>\...` → `data/...`（相对路径）
  - `<OLD_PROJECT_ROOT>\...` → 相对路径

### 2. 架构重构
- [x] 统一数据处理架构到 `EEG_preprocess/`
- [x] 删除 `iEEG_preprocess/` 文件夹
- [x] 更新所有代码引用
- [x] 删除 `run_v8.py` 便捷脚本

### 3. Git 配置
- [x] 创建 `.gitignore` 文件
  - 忽略大型数据文件（.npy, .edf）
  - 忽略模型检查点（.pth, .pt）
  - 忽略 IDE 配置（.idea, .vscode）
  - 忽略虚拟环境

## ⚠️ 需要注意的文件

### .idea/ 文件夹
- 包含 IDE 配置，可能有本地路径
- **建议**: 在 .gitignore 中已忽略，确保不要提交

### experiments/ 文件夹
- 包含实验配置和时间线，已清理路径
- 保留用于重现实验结果
- **注意**: 这些文件引用数据文件，但数据文件本身不应提交

## 📋 开源前最终检查

### 必须完成
- [ ] 添加 LICENSE 文件（选择开源许可证）
- [ ] 完善 README.md（已更新数据处理部分）
- [ ] 检查是否有敏感信息：
  - [ ] 个人邮箱
  - [ ] API 密钥
  - [ ] 密码
  - [ ] 患者真实姓名或敏感医疗信息

### 推荐完成
- [ ] 添加 CONTRIBUTING.md（如果接受贡献）
- [ ] 添加 CITATION.bib（如果有对应论文）
- [ ] 添加示例数据或数据下载说明
- [ ] 添加环境配置说明
- [ ] 测试在干净环境中安装和运行

## 📄 建议的许可证

根据项目性质，建议选择以下之一：

1. **MIT License** - 最宽松，允许商业使用
2. **Apache 2.0** - 包含专利授权
3. **GPL v3** - Copyleft，衍生作品必须开源
4. **BSD 3-Clause** - 类似 MIT，但不允许使用项目名称背书

## 🔍 验证命令

提交到 GitHub 前，运行以下检查：

```powershell
# 检查是否还有本地路径
python scripts/clean_local_paths.py --dry-run

# 搜索可能的敏感信息
git grep -i "password\|secret\|api_key\|token"

# 检查大文件
git ls-files -z | xargs -0 du -h | sort -h | tail -20

# 验证 .gitignore 生效
git status --ignored
```

## 📦 数据处理说明

由于原始 EDF 数据文件不能公开，建议：

1. 在 README 中说明数据集来源：
   - CHB-MIT: https://physionet.org/content/chbmit/1.0.0/
   - HUANHU: 需要说明获取方式或注明私有数据集

2. 提供预处理脚本和配置，让其他研究者可以：
   - 下载公开数据集（CHB-MIT）
   - 使用相同的预处理流程
   - 重现实验结果

## 🚀 发布步骤

1. **初始化 Git 仓库**
   ```bash
   git init
   git add .
   git commit -m "Initial commit"
   ```

2. **创建 GitHub 仓库**
   - 在 GitHub 上创建新仓库
   - 不要选择 "Initialize with README"（已有本地 README）

3. **推送到 GitHub**
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/Dual-Branch-Net.git
   git branch -M main
   git push -u origin main
   ```

4. **检查 GitHub 上的文件**
   - 确认没有 .npy/.edf 文件
   - 确认没有 .idea/ 文件夹
   - 确认 README 显示正常

## ✅ 清理脚本位置

路径清理脚本已保存在：
- `scripts/clean_local_paths.py`

如需再次清理或检查：
```powershell
# 检查模式（不修改文件）
python scripts/clean_local_paths.py --dry-run

# 执行清理
python scripts/clean_local_paths.py
```

## 📝 注意事项

1. **数据隐私**: HH 数据集似乎是私有数据，确保：
   - 不包含能识别患者的信息
   - 患者编号已匿名化（hh01-hh06）
   - 符合医疗数据使用协议

2. **代码质量**: 开源前建议：
   - 移除调试代码和注释掉的代码
   - 统一代码风格
   - 添加必要的文档字符串

3. **依赖管理**: 
   - requirements.txt 已存在
   - 确保版本号准确
   - 测试在干净环境中安装

---

**生成时间**: 2026-12-04
**清理文件数**: 140 个 JSON 文件
**状态**: ✅ 准备就绪（需完成许可证和最终检查）
