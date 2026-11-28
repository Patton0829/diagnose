# diagnose 转辙机故障诊断

仓库包含双向注意力 CNN 源码、茂名 8 类共 640 张原始小波 PNG 和样本索引。训练采用原来的 449 条训练、191 条验证划分，默认 100 轮、批大小 16、种子 42。

在服务器上克隆或拉取仓库后，在仓库根目录使用 Python 3.11 创建环境并运行。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u train.py
```

每次训练在 `outputs/` 创建新的结果目录。Slurm 作业可用 `--output` 指定结果目录。

- `acc_data.json` 和 `loss_data.json` 每轮更新，供作业页面显示训练曲线。验证指标在 `training.jsonl` 中。
- `acc.json` 和 `loss.json` 是已实跑的 100 轮训练指标。
- 本地训练生成 `model.h5`、`class_indices.json`、`predictions.csv`、`fault_records.jsonl` 和 `diagnosis_summary.json`。
- 逐样本预测保留原始波形的来源标识。原始波形可从完整数据包取得。
