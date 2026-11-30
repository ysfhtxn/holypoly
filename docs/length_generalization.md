# 按标称长度检验泛化

从已完成的配套数据集派生新的长度和序列 manifest。以 0、20、40、80、100 nt
训练时，保留这些组中原来的 train 和 validation。60 和 150 nt 只取原来的 test。
每个 read 沿用原 split、信号坐标和构建弱标签。序列表按保留的 read ID 筛选，
并绑定新长度表的 SHA256。这样 60 和 150 nt 的 read 也不会进入训练的序列分支。

| 测试组 | 与训练长度的关系 | 评估 |
| --- | --- | --- |
| 60 nt | 在 40 和 80 nt 之间 | 插值 |
| 150 nt | 超过最大训练长度 100 nt | 外推 |

## 准备数据

在项目根目录设置一个已完成的源数据集和新的输出目录。相对路径以外部 work root 为准。

```bash
SOURCE_DATASET="metadata/example-head-free-qc"
LENGTH_DATASET="metadata/length-generalization-$(date +%Y%m%d-%H%M%S)"

PYTHONPATH=src .venv/bin/python -B -m holypoly.datasets.build_length_generalization \
  --config configs/local.yaml --source-dataset "$SOURCE_DATASET" \
  --output-dir "$LENGTH_DATASET" \
  --train-lengths 0 20 40 80 100 --test-lengths 60 150 --dry-run
```

核对各 split、长度组和配套序列计数后，将 `--dry-run` 改为 `--run`。
制作只访问现有 manifest 与数据集摘要。新目录中的
`length_generalization_dataset.json` 记录来源、各组计数、插值或外推类型以及两张新表的
SHA256。

## 从原始 Bonito 开始训练

显式选一张物理 GPU。训练预检会报告信号样本量、资源需求和本次配置。

```bash
GPU_ID=0 EXPERIMENT_ID="length-generalization-$(date +%Y%m%d-%H%M%S)" EPOCHS=5 \
RESUME=0 INITIALIZE_FROM="" RESUME_FROM="" \
HEAD_TYPE=tcn BATCH_SIZE=32 EVAL_BATCH_SIZE=4 SEED=20260923 \
STATUS_SUPERVISION=1 LAMBDA_LENGTH=1 LAMBDA_STATUS=1 LAMBDA_BASECALL=0.1 \
USE_TIMING_REFERENCE=0 TIMING_REFERENCE_MANIFEST="" \
bash scripts/run_joint_training.sh --dataset-dir "$LENGTH_DATASET" configs/local.yaml --dry-run
```

从原始 Bonito 和新 Poly heads 开始，新训练完成后才读取 60 和 150 nt 的测试信号。
预检通过后去掉 `--dry-run` 启动训练。目录入口允许恢复这个实验自己的 checkpoint，
以同一套 manifest 和配置继续运行。

## 评估

训练入口按 validation 的长度 MAE 选轮，再推理 test。这里的 validation 只有训练长度组。
在外部 work root 的 `results/training_evaluation/<run-id>/test-best-validation/`
查看 `metrics_by_group.tsv`、`predictions.tsv` 和按实际 nt 数值绘制的测试图。
分别报告 60 和 150 nt 的 MAE、带符号偏差、±1/5/10 nt 比例和预测失败数。

要把 0 到 150 nt 画在同一张图，可用这个 checkpoint 评估源数据集的完整 test split。
先核对源 test 的 read ID 与本次 train/validation 无交集，再运行
`holypoly.training.evaluate --split test`，将 `--manifest` 指向源长度表，并选择新输出目录。
随后给 `scripts/plot_training.py --predictions <new-predictions.tsv>` 增加
`--training-lengths 0 20 40 80 100`。图中会标明已见长度、60 nt 插值和 150 nt 外推，
每个点仍来自 test read。

评估针对源入选队列的构建标称弱标签。同时保留了原来的平台筛选、参考主体和测序条件，
因此结果衡量同一来源队列上未训练过的标称长度，逐 read 真值和跨批次泛化仍需独立验证。
