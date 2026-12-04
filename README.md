# Dual_Branch_Net

本项目用于 CHB-MIT 头皮 EEG 和 HUANHU（HH）颅内 EEG 的患者内癫痫发作预测。默认模型为 Dual_Branch_Net V8。训练和测试使用已切分的 5 秒窗口，预测提前期（SPH）为 5 分钟，预测区间（SOP）为 15 分钟。

## 文件布局

| 位置 | 内容 |
| --- | --- |
| `data/CHB-MIT/` | 18 位患者、80 个有效折、320 个数组 |
| `data/HUANHU/` | 6 位患者、26 个有效折、104 个数组。患者 1 使用 82 通道、6 折配置 |
| `model/Dual_Branch_Net.py` | Dual_Branch_Net V8，融合时域和频谱特征 |
| `model/` | 对比模型及 TA_STS_ConvNet 和 STS_HGCN_AL 所需的小波滤波器 |
| `EEG_dataset/` | 时域和 STFT 配对读取、内存映射、Welch 特征 |
| `EEG_preprocess/`、`scripts/` | EDF 读取、通道选择、切窗、频谱计算、标注与时间线处理 |
| `EEG_trainer/`、`EEG_eval/`、`EEG_utils/` | 训练循环、模型选择、嵌套划分、报警校准与评估 |
| `experiments/` | 有效折清单、标注和时间线。训练时也会在这里创建独立的检查点目录 |
| `evaluation/runs/` | 测试时生成的评估报告 |

每折包含四个数组。以第 0 折为例，`preictal0.npy` 和 `val_interictal0.npy` 分别表示发作前窗口与连续发作间期窗口，对应频谱为 `preictal_stft0.npy` 和 `val_interictal_stft0.npy`。HH 患者目录使用匿名编号 `hh01` 至 `hh06`，训练和测试的 `--patient_id` 对应取值为 1 至 6。各患者沿用原有折号和通道顺序。实际参与训练的患者与折号以 `experiments` 下的 `folds.json` 和 HH 患者配置为准。

## 运行

在本项目根目录运行。可使用本机已有的 `ieeg_env`，或在独立 Python 环境中执行 `python -m pip install -r requirements.txt`。GPU 训练需安装与设备匹配的 PyTorch。

```powershell
# 查看训练计划（不实际训练）
python train.py --models Dual_Branch_Net --dry_run  # CHB-MIT
python train_iEEG.py --models Dual_Branch_Net --dry_run  # HUANHU

# CHB-MIT，患者 1
python train.py --patient_id 1 --models Dual_Branch_Net --batch_size 16
python test.py --patient_id 1 --models Dual_Branch_Net --batch_size 16

# HUANHU，患者 1
python train_iEEG.py --patient_id 1 --models Dual_Branch_Net --batch_size 16
python test_iEEG.py --patient_id 1 --models Dual_Branch_Net --batch_size 16
```

测试读取对应训练产生的检查点。已有检查点可通过 `--checkpoint_dir` 指定实验根目录，其下应有 `model/<CHB或HH>/<模型名>/<患者号>/` 及各折权重。CPU 训练使用 `--cuda false`，CPU 测试使用 `--using_cuda false`。

训练和测试均可通过 `--models` 选择 `Dual_Branch_Net`、`STS_HGCN_AL`、`TA_STS_ConvNet`、`LMA-EEGNet` 或 `Three_tower_transformer`。

## 数据处理

### 架构说明

数据处理采用统一的双层架构：

**入口层（EEG_preprocess/）**
- `chb_preprocess.py` - CHB-MIT (EEG) 数据处理入口（旧版独立实现）
- `hh_preprocess.py` - HUANHU (iEEG) 数据处理入口（调用 scripts/ 核心实现）
- `chb_edf_file.py` / `hh_edf_file.py` - EDF 文件读取和通道选择
- `chb_stft.py` - CHB 短时傅里叶变换
- `hh_seizure_annotations.json` / `hh_patient1_annotations.json` - HH 发作标注

**核心实现层（scripts/）**
- `prepare_chb_prediction_data.py` - CHB 发作前数据处理核心实现
- `prepare_hh_prediction_data.py` - HH 发作前数据处理核心实现
- `prepare_val_interictal.py` - 连续间期数据处理（CHB 和 HH 通用）
- `recover_prediction_timeline.py` - 时间线恢复和验证
- `audit_*.py` - 数据质量审计工具

### 处理命令

现有 424 个数组可直接用于训练和评估。如需从原始 EDF 重新处理数据：

**1. CHB-MIT (头皮 EEG) 数据处理**

```powershell
# 处理单个患者的发作前数据（SPH=300s, SOP=900s）
python scripts/prepare_chb_prediction_data.py --patient_id 1

# 批量处理多个患者
python scripts/prepare_chb_prediction_data.py --patient_id 1 2 3 4 5

# 仅审计，不生成数据
python scripts/prepare_chb_prediction_data.py --patient_id 1 --audit_only

# 处理连续间期数据
python scripts/prepare_val_interictal.py --dataset CHB --patient_id 1
```

**2. HUANHU (颅内 iEEG) 数据处理**

```powershell
# 处理单个患者的发作前数据（SPH=300s, SOP=900s）
python EEG_preprocess/hh_preprocess.py --patient_id 1

# 批量处理多个患者
python EEG_preprocess/hh_preprocess.py --patient_id 1 3 4 5 6

# 仅审计，不生成数据
python EEG_preprocess/hh_preprocess.py --audit_only

# 处理连续间期数据
python scripts/prepare_val_interictal.py --dataset HH --patient_id 1
```

**3. STFT 频谱计算**

```powershell
# 检查已有间期数据的 STFT 配对（不实际生成）
python scripts/prepare_val_interictal.py --dataset CHB --stft-only --dry-run
python scripts/prepare_val_interictal.py --dataset HH --stft-only --dry-run

# 为现有时域数组生成 STFT 频谱
python scripts/prepare_val_interictal.py --dataset CHB --patient_id 1 --stft-only
python scripts/prepare_val_interictal.py --dataset HH --patient_id 1 --stft-only
```

**4. 数据验证和审计**

```powershell
# 审计 HH 源文件标注
python scripts/audit_hh_source_annotations.py

# 审计预测输入数据
python scripts/audit_prediction_inputs.py --dataset CHB --patient_id 1
python scripts/audit_prediction_inputs.py --dataset HH --patient_id 1

# 恢复和验证预测时间线
python scripts/recover_prediction_timeline.py --dataset CHB --patient_id 1
```

### 数据要求

从原始 EDF 重建需要：
- 原始 EDF 文件（按 `data/<dataset>/<patient>/seizure/` 和 `unseizure/` 组织）
- 发作标注（CHB 使用 SUMMARY 文件，HH 使用 JSON 标注）
- 预处理参数：SPH（预测提前期）、SOP（预测区间）、窗口长度、步长
- 足够的磁盘空间用于生成时域和频谱数组

HH 时间线中的源文件引用使用匿名编号。默认训练和测试直接使用本项目的有效折、时间线与数组，无需重新处理。
