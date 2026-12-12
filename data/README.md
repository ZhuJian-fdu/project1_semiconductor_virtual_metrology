# PHM 2016 CMP 数据交付

从比赛页下载训练与早期测试包、最终验证包、验证和测试答案包，再将 ZIP 作为 `--archive` 参数传给下载脚本。链接失效时可从说明中的 Dropbox 下载首包，并在 akangel0307 的镜像中查看训练、测试、验证和答案目录。在可联网电脑下载后把完整 ZIP 传到服务器即可。 [官方比赛页](https://phmsociety.org/conference/annual-conference-of-the-phm-society/annual-conference-of-the-prognostics-and-health-management-society-2016/phm-data-challenge-4/) · [官方说明中的 Dropbox](https://www.dropbox.com/s/1ihr7wkmrj7nfyw/2016%20PHM%20DATA%20CHALLENGE%20CMP%20DATA%20SET.zip?dl=1) · [CSV 镜像目录](https://github.com/akangel0307/PHM-Data-Challenge/tree/master/data/2016%20PHM%20Data%20Challenge)

也可以直接解压到 `data/raw/` 下，支持任意子目录。默认模式要求以下文件名。若镜像答案文件名不同，核对标签列与对应轨迹键后，调整 `label_globs` 或在本地使用下面的标准名称。

| 数据 | 轨迹文件 | 标签文件 |
|---|---|---|
| 官方训练 | `CMP-training-*.csv`，后缀为分片号 | `CMP-training-removalrate.csv` |
| 官方验证 | `CMP-validation-*.csv`，后缀为分片号 | `CMP-validation-removalrate.csv` |
| 官方测试 | `CMP-test-*.csv`，后缀为分片号 | `CMP-test-removalrate.csv` |

当前上表六类文件均已获得。官方旧 ZIP 链接返回 404，Dropbox 响应不是有效 ZIP。实际使用 akangel0307 镜像提交 `00d443e3f57379e3ad3d12c15a0738282b8210e5`，558 个导入 CSV 均逐文件匹配该提交的 SHA-256。导入后请通过 `inspect_data.py` 核对文件清单、行数、SHA-256、标签覆盖率、孤立标签和跨集合重复。ZIP 自身通过 CRC 校验，SHA-256 记录本地数据版本。官方未在已查阅材料中提供供比对的文件摘要。混用来源时需以两个来源的实际文件哈希和键覆盖核验一致性。输入中存在孤立标签或重复标签键时脚本会停止并报告所在划分。

`data/processed/` 是自动生成的缓存。原始文件、样本划分或特征配置变化后重新运行预处理。企业数据可以替换文件匹配规则、样本键、工艺阶段、时间、连续变量、分类变量和目标列。标签文件必须明确关联同一加工单元。建议企业数据用显式特征白名单，按字段可用时点审查派生量和下游量测字段。
