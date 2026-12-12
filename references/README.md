# 文献与原始资料

| 年份 | 文献 | DOI | 与项目的关系 |
|---|---|---|---|
| 2016 | [PHM 2016 Data Challenge CFP](https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf) | — | CSV 字段、目标粒度、训练和提交格式 |
| 2022 | [Predicting the Wafer Material Removal Rate for Semiconductor Chemical Mechanical Polishing Using a Fusion Network](https://www.mdpi.com/2076-3417/12/22/11478) | 10.3390/app122211478 | 统计特征、阶段编码、分支融合 |
| 2024 | [Physics-Informed Multi-Task Learning for Material Removal Rate Prediction in Semiconductor Chemical Mechanical Planarization](https://www.nist.gov/publications/physics-informed-multi-task-learning-material-removal-rate-prediction-semiconductor) | 10.1109/ICPHM61352.2024.10627679 | Preston 模型、辅助任务和约束 |
| 2025 | [A Comparative Study of Semiconductor Virtual Metrology Methods and Novel Algorithmic Framework for Dynamic Sampling](https://www.nist.gov/publications/comparative-study-semiconductor-virtual-metrology-methods-and-novel-algorithmic) | 10.1109/TSM.2025.3531920 | 设备状态漂移、在线学习、动态量测 |
| 2023 | [Semi-Supervised Deep Kernel Active Learning for Material Removal Rate Prediction in Chemical Mechanical Planarization](https://www.mdpi.com/1424-8220/23/9/4392) | 10.3390/s23094392 | 轨迹阶段对齐、半监督回归、主动抽样 |

阅读笔记基于 MDPI 正文及 NIST PDF 的相关方法章节。官方数据说明与四篇论文 PDF 均已下载至 `references/papers/` 并核对标题与页数。联网环境下可运行 `python scripts/download_data.py --papers`，或从 [2022 PDF](https://www.mdpi.com/2076-3417/12/22/11478/pdf)、[2024 PDF](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957637)、[2025 PDF](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=958452) 和 [2023 PDF](https://www.mdpi.com/1424-8220/23/9/4392/pdf) 保存。
