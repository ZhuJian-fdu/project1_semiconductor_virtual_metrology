# 基于机器学习的半导体工艺虚拟量测

本项目用 PHM 2016 化学机械平坦化（CMP）设备轨迹预测晶圆阶段的平均材料去除率（MRR）。Virtual Metrology（VM）用真实量测标签训练一个回归模型，之后可从新晶圆的过程信号估计质量指标。这里需要完整的 CMP 阶段轨迹，属于阶段结束后的量测估计。标签由 CMP 前后的材料厚度测量推得。 [PHM Society 原始任务](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf)

## 当前交付状态

已从版本固定的 PHM 2016 CMP 镜像导入 558 个 CSV，三套传感器和标签均已审计。所有八个模型都通过真实数据快速运行。正式结果、消融、ONNX 一致性与待验证事项见[详细项目报告](docs/project_report_detailed.md) · [实验报告](docs/experiment_report.md)。单元测试通过 `python -m pytest tests/ -q` 执行。

本次训练使用 NVIDIA GeForce RTX 5090，PyTorch 2.7.1+cu128。传统模型训练与所有基础模型的统一推理计时使用 CPU。 [运行环境](outputs/metrics/environment.json)

公开仓库保留可复跑代码、汇总结果和代表性图表。数据、逐样本预测、模型权重和实际 ONNX 文件可在本地按下文命令取得或生成。

## 项目结构

| 路径 | 职责 |
|---|---|
| `configs/default.yaml` | CSV 适配、样本键、传感器、设备和超参数 |
| `data/raw`、`data/processed` | 原始文件、对齐的特征缓存与处理审计 |
| `src`、`scripts` | 数据、模型、训练与评价模块及命令行 |
| `notebooks/data_analysis.ipynb` | 查看 EDA 表格与图形 |
| `outputs` | 环境信息、权重、评价、图形、预测和 ONNX |
| `references`、`docs` | 文献、数据说明、实验报告和 FPGA 方案 |

## 环境与复跑

Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows 11 / PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

GPU 会话可执行 `nvidia-smi` 和 `python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` 检查设备。CUDA 版 PyTorch 应采用与机器驱动相容的构建。训练可用 `--device cuda` 强制检查 CUDA，也可用 `--device cpu` 在 CPU 上运行。

以下命令都从项目根目录执行。

```bash
python scripts/download_data.py --papers
python scripts/inspect_data.py
python scripts/prepare_data.py
python -m pytest tests/
python scripts/benchmark.py --models all --quick
python scripts/benchmark.py --models all --experiments
python scripts/evaluate.py --model mlp
python scripts/export_onnx.py --model mlp --seed 2026
python scripts/export_onnx.py --model mlp --variant mlp_small --seed 123
python scripts/export_onnx.py --model cnn1d --variant cnn_small --seed 2026
```

手动下载训练/测试、验证和答案 ZIP 后，可用 `python scripts/download_data.py --archive 主数据.zip --archive 验证.zip --archive 答案.zip` 导入。详见[下载指引](data/README.md)。单模型用 `python scripts/train.py --model mlp`，其中 `mlp` 可替换为表中的任一命令名。快速模式输出至 `outputs/quick`，深度模型最多训练两个 epoch。正式运行默认对随机模型使用三个种子，对确定性模型运行一次。单次重复的标准差留空。

## 方法与模型

以 `(WAFER_ID, STAGE)` 组装完整轨迹，用 `WAFER_ID` 检查跨划分重复。填充值、特征筛选、类别词表和标准化参数均由训练集拟合。两种输入共用同一份样本清单，统计特征在原始采样点上计算，时序模型使用固定时间网格。绝对时间、晶圆编号和标签与模型输入隔离。处理细节见[数据说明](docs/dataset_description.md)。

官方测试集共 424 个晶圆阶段样本。随机模型结果为三个种子的均值 ± 样本标准差。

| 模型 | 方法 | 输入 | MAE | RMSE | R² |
|---|---|---|---:|---:|---:|
| `xgboost` | 梯度提升树 | `[B,D]` | 3.544 ± 0.058 | 8.980 ± 2.268 | 0.904 ± 0.050 |
| `mlp` | 全连接 ReLU | `[B,D]` | 8.098 ± 2.215 | 14.678 ± 4.760 | 0.736 ± 0.171 |
| `cnn1d` | 时间卷积与池化 | `[B,F,T]` | 8.796 ± 2.983 | 15.179 ± 2.988 | 0.730 ± 0.100 |
| `lstm` | 门控递归 | `[B,T,F]` | 9.119 ± 1.221 | 50.396 ± 34.548 | -2.817 ± 3.866 |
| `random_forest` | 袋装回归树 | `[B,D]` | 9.605 ± 0.233 | 51.546 ± 1.664 | -2.043 ± 0.194 |
| `mean` | 训练均值 | `统计数组接口` | 29.102 | 31.783 | -0.156 |
| `ridge` | L2 正则最小二乘 | `[B,D]` | 40.962 | 77.552 | -5.883 |
| `linear` | 普通最小二乘 | `[B,D]` | 112.795 | 835.480 | -797.792 |

模型每个样本返回一个 MRR 标量。本次正式运行生成的 `outputs/metrics/benchmark_summary.csv` 收录 MAE、MSE、RMSE、R²、耗时、参数量等。`outputs/figures` 保存真实值对照、误差、训练和复杂度图及源表。没有足够测试标签时报告独立内部测试集，并为官方测试记录生成预测 ZIP。样本时间尺度、设备迁移和可解释性的限制见[实验报告](docs/experiment_report.md)。

![PHM 测试集模型 MAE](outputs/figures/12_mae_comparison_official_test.png)

以上 ONNX 命令使用本次验证集 MSE 选出的种子。三个 ONNX 均通过 ONNX Runtime 一致性验证，产物位于 `outputs/onnx/`。异常标签敏感性分析可用 `python scripts/benchmark.py --config configs/extreme_label_sensitivity.yaml --models mean linear ridge random_forest xgboost` 复跑。

[文献目录](references/README.md)收录特征融合、Preston 机理、多任务学习、动态抽样和半监督学习研究。本项目采用独立 Benchmark 协议。轻量 MLP 可作为第一版 FPGA 验证对象，精度与时延取舍需结合实测和综合结果。 [FPGA 准备文档](docs/fpga_deployment.md)
