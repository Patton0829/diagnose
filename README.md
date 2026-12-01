# diagnose 转辙机故障诊断

仓库包含双向注意力 CNN 源码、茂名 8 类共 640 张原始小波 PNG 和样本索引。训练采用原来的 449 条训练、191 条验证划分，默认 100 轮、批大小 16、种子 42。

在服务器上克隆或拉取仓库后，在仓库根目录使用 Python 3.11 创建环境并运行。

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -u train.py
```

训练默认使用固定目录 `outputs/`。Slurm 作业可用 `--output` 指定结果目录。

- `acc_data.json` 和 `loss_data.json` 每轮更新，供作业页面显示训练曲线。验证指标在 `training.jsonl` 中。
- `acc.json` 和 `loss.json` 是已实跑的 100 轮训练指标。

## 训练和诊断产物

模型和结果保存在本算法目录下的 `outputs/`。每个算法保留一份当前模型和一份诊断结果。

```text
diagnose/outputs/
├── live.log
├── acc_data.json
├── loss_data.json
├── model/
│   ├── model.h5
│   ├── class_indices.json
│   ├── class_labels.json
│   └── manifest.json
└── diagnosis/
    ├── predictions.csv
    ├── fault_records.jsonl
    └── diagnosis_summary.json
```

重复训练成功后，替换 `outputs/model/` 和 `outputs/diagnosis/`。训练中断时，上次成功发布的模型和诊断结果仍可读取。

```bash
.venv/bin/python -u predict.py
```

默认加载 `outputs/model/`，直接读取 `data/images/maoming/` 中训练时划出的全部 191 张验证图，并根据目录标签计算准确率、宏平均 F1 和宏平均召回率。图像和原始样本索引由仓库已有数据提供。

可以用 `--data-dir` 指定独立测试集。若图片按训练类别名分目录，添加 `--labeled` 可计算测试指标。可以用 `--model` 加载指定的模型目录或模型文件。每次诊断成功后整体替换 `outputs/diagnosis/`，保留当前模型。

`diagnosis_summary.json` 的 `split` 区分 `validation` 和 `test`。`fault_records.jsonl` 包含预测为故障的样本，保留样本 ID、故障类型、动作方向和置信度。
