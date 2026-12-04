# GitHub 部署指南

## 仓库信息
- **仓库地址**: https://github.com/lr0326/EEG-Dual-Branch-Model.git
- **项目名称**: EEG-Dual-Branch-Model
- **本地路径**: 项目所在目录

---

## 方法一：使用自动化脚本（推荐）

### 前提条件
确保已安装Git。检查方法：
```powershell
git --version
```

如果显示版本号，说明已安装Git，可以继续。

### 执行步骤

1. **打开PowerShell**（以管理员身份运行）

2. **切换到项目目录**
   ```powershell
   cd "path\to\Dual_Branch_Net"
   ```

3. **运行部署脚本**
   ```powershell
   .\deploy_to_github.ps1
   ```

4. **按提示确认推送**
   - 脚本会自动完成初始化、添加文件、提交等操作
   - 最后会询问是否推送，输入 `y` 确认

---

## 方法二：手动命令行操作

如果自动脚本遇到问题，可以手动执行以下命令：

### 1. 打开PowerShell并切换到项目目录
```powershell
cd "path\to\Dual_Branch_Net"
```

### 2. 初始化Git仓库
```powershell
git init
```

### 3. 配置Git用户信息（首次使用需要）
```powershell
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### 4. 添加所有文件到暂存区
```powershell
git add .
```

### 5. 查看待提交文件（可选）
```powershell
git status
```

### 6. 创建初始提交
```powershell
git commit -m "Initial commit: EEG Dual-Branch seizure prediction model"
```

### 7. 设置主分支为main
```powershell
git branch -M main
```

### 8. 添加远程仓库
```powershell
git remote add origin https://github.com/lr0326/EEG-Dual-Branch-Model.git
```

### 9. 推送到GitHub
```powershell
git push -u origin main
```

**如果远程仓库已有内容，需要强制推送：**
```powershell
git push -f origin main
```

---

## 方法三：使用GitHub Desktop（最简单）

### 1. 下载安装GitHub Desktop
- 访问: https://desktop.github.com/
- 下载并安装

### 2. 登录GitHub账号
- 打开GitHub Desktop
- 点击 File → Options → Accounts
- 登录你的GitHub账号

### 3. 添加本地仓库
- 点击 File → Add local repository
- 选择本地项目目录
- 如果提示"不是Git仓库"，选择"创建仓库"

### 4. 发布到GitHub
- 在左侧看到所有更改的文件
- 在底部填写提交信息: "Initial commit"
- 点击 "Commit to main"
- 点击顶部的 "Publish repository"
- 仓库名称填写: `EEG-Dual-Branch-Model`
- 确认推送

---

## 如果未安装Git

### Windows安装Git

1. **下载Git for Windows**
   - 访问: https://git-scm.com/download/win
   - 下载64位安装包

2. **安装Git**
   - 运行安装程序
   - 选择默认选项即可
   - 重要：勾选"Git Bash Here"和"Git GUI Here"

3. **验证安装**
   - 打开新的PowerShell窗口
   - 运行: `git --version`
   - 应显示版本号

4. **配置Git**
   ```powershell
   git config --global user.name "lr0326"
   git config --global user.email "your.email@example.com"
   ```

---

## 身份验证设置

GitHub不再支持密码验证，需要使用以下方式之一：

### 方法A：Personal Access Token（推荐）

1. **生成Token**
   - 访问: https://github.com/settings/tokens
   - 点击 "Generate new token (classic)"
   - 勾选 `repo` 权限
   - 点击底部 "Generate token"
   - **立即复制Token**（只显示一次）

2. **使用Token推送**
   - 执行 `git push` 时
   - 用户名: `lr0326`
   - 密码: **粘贴刚才复制的Token**

3. **保存凭据（避免每次输入）**
   ```powershell
   git config --global credential.helper wincred
   ```

### 方法B：SSH密钥

1. **生成SSH密钥**
   ```powershell
   ssh-keygen -t ed25519 -C "your.email@example.com"
   ```
   - 按Enter使用默认路径
   - 设置密码（可选）

2. **查看公钥**
   ```powershell
   cat ~/.ssh/id_ed25519.pub
   ```

3. **添加到GitHub**
   - 访问: https://github.com/settings/keys
   - 点击 "New SSH key"
   - 粘贴公钥内容
   - 点击 "Add SSH key"

4. **修改远程仓库URL为SSH**
   ```powershell
   git remote set-url origin git@github.com:lr0326/EEG-Dual-Branch-Model.git
   ```

---

## 常见问题

### Q1: 推送时提示"远程仓库有不同的历史"
**解决方案**：使用强制推送（会覆盖远程内容）
```powershell
git push -f origin main
```

### Q2: 推送失败，提示身份验证错误
**解决方案**：使用Personal Access Token而不是密码

### Q3: 文件太大无法推送
**解决方案**：检查是否忽略了大文件
```powershell
# 查看.gitignore是否生效
git check-ignore -v data/**/*.npy
```

### Q4: 推送速度很慢
**解决方案**：
1. 使用国内镜像或代理
2. 或等待推送完成（首次推送会慢）

### Q5: 想要排除某些文件
**解决方案**：编辑 `.gitignore` 文件，添加要忽略的文件模式

---

## 推送后检查清单

推送成功后，请访问仓库页面确认：

- [ ] README.md 显示正常
- [ ] 文件结构完整
- [ ] 没有包含 .npy 或 .edf 数据文件
- [ ] 没有包含 .idea/ 文件夹
- [ ] LICENSE 文件已添加（如果需要）

---

## 后续更新操作

项目推送成功后，以后更新代码使用：

```powershell
# 添加修改的文件
git add .

# 提交更改
git commit -m "描述你的更改"

# 推送到GitHub
git push origin main
```

---

## 需要帮助？

如果遇到问题：
1. 检查错误信息，通常会提示具体原因
2. 使用 `git status` 查看当前状态
3. 使用 `git log` 查看提交历史
4. 查看GitHub仓库的Issues或讨论区

---

**创建时间**: 2026-12-04  
**目标仓库**: https://github.com/lr0326/EEG-Dual-Branch-Model.git
