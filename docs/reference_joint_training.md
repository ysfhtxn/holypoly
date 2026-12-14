# 参考 head 序列监督与联合训练

2026-10-28 起，这是新数据与新常规训练的默认流程，入口见
[当前默认流程](default_workflow.md)。保留原 manifest、长度标签、原网络结构和旧实验。
head 序列 manifest 与长度 manifest 配套制作；历史冻结入口用于旧实验和对照。

## 标签与训练方式

序列监督来自已有参考 FASTA 中的 **head 内部序列**。FASTA 仍按 head–Poly 的约定解释为
head；不把标称长度复制成 `AAAA…`，也不把 Dorado 的整条 basecall 当真值。

1. 仅使用指定长度 manifest 的 read ID，严格继承 train/validation/test split。
2. 用 Dorado BAM 比对和 move table 找到 head 内部的一段信号。默认取 96 bp，
   距 head 两端至少 32 bp，优先选靠 head 末端的有效窗口。
3. 要求连续完全匹配参考、无 indel、MAPQ ≥20、每个碱基 Q≥15；窗口不得含超过
   4 bp 的同聚物，并须在 head 和该条 basecall 中唯一。排除共享 move 边界的切口。
   这里的同聚物过滤只用于挑选序列监督窗口，不改变 Poly 定义。
4. 信号窗口最多 4096 samples，不与原 Poly 候选重叠；检查方向和 raw 长度。
   反向 BAM 的目标取反向互补，使其与原始信号采集方向一致。
5. 未见到、重复 primary、筛选失败等情况均保留在 `audit.tsv`，不伪造序列标签。

序列标签记录 `reference_head_exact_match`，信号边界记录
`dorado_moves_provisional`，并保留源 manifest、参考的 SHA256。
这些是参考支持的筛选标签；不是独立确认的逐 read 真值。

每次更新分别 forward 原 Poly 候选和独立 head 片段，二者使用同一个 encoder：

```text
joint_loss = lambda_length × Huber(predicted_length, 原 长度标签)
             + lambda_status × CE(shared_status_logits, 弱状态标签)
             + lambda_basecall × Bonito 原生 CTC-CRF(head_signal, reference_head)
```

原始 manifest 是 `length_only`。联合入口默认启用 `--supervise-status`：
沿用原 manifest 的 `label_status`，记录来源为 `construct_nominal_weak_supervision`；
0 nt 构建监督 `zero_nt`，正标称长度构建监督 `poly_present`。
这不是逐 read 生物学真值，不按 basecaller 长度改标签，也不引入 `<5 nt` 新定义。
原 manifest、长度目标和 `length_only` 字段保持原样，location 始终 ignore。

Status loss 为原两个 head 的 status logits 均值上的三分类交叉熵，
只计算一次；两个现有 status 分支均可获得梯度，无需改网络结构。
保留 `failure` 类，但当前数据没有 failure 标签，不能由此声称学会检测失败。
联合入口目前使用普通 CE，不做类别重采样或加权；训练类别数量写入 `joint_config`，
后续根据 validation 的负样本召回和正样本误判判断是否需要平衡。

保留 Bonito 原 CRF head、
解码及参数名称；冻结卷积、upsample、CRF 和较早 Transformer，仅解冻最后 N 层。
序列损失使用 Bonito 原生 CTC-CRF。新训练有逐 read `s_local` 时默认使用 TCN 门控
积分长度头，其余数据可使用 sum pooling。

脚本默认：5 轮、长度 batch=32（直接 CLI 默认 4）、head batch=1、最后 1 层、head LR=1e-3、
encoder LR=1e-5、Huber delta=10 nt、basecall 权重=0.1、seed=20260923。
它们是小实验起点，尚未证实为最佳参数。
Status 在脚本和 CLI 中均默认开启；可显式设置
`LAMBDA_LENGTH=1 LAMBDA_STATUS=1 LAMBDA_BASECALL=0.1`。
旧两项 loss 续训需使用 `--no-supervise-status`，脚本中的显式两项消融用
`STATUS_SUPERVISION=0`，旧 checkpoint 和结果不被改写。
length/status 权重未显式指定时取配置文件，启用状态后 location 权重记为 0。

联合入口默认启用训练数据读取优化：`--pod5-reader-cache-size 8` 和
`--prefetch-batches 2`。长度与序列数据流各自复用最多 8 个 POD5 Reader，
避免并发使用同一文件句柄；每个数据流用一个 CPU 后台线程按原顺序预取。
每个队列最多存 2 个 batch，另有正在准备和正在消费的 batch；不全量缓存信号，
不创建 DataLoader 多进程，GPU forward/backward 始终在主线程执行。
训练、validation、baseline 和选中 checkpoint 的序列 test 均使用此设置。
退出或异常时，先等待预取线程结束当前读取，再关闭缓存句柄。

脚本参数对应 `POD5_READER_CACHE_SIZE=8 PREFETCH_BATCHES=2`。
直接续训可保留原命令，也可显式追加以下参数调整读取开销：

```bash
--pod5-reader-cache-size 8 --prefetch-batches 2
```

两者都设置为 0 可恢复逐条打开和同步读取。它们记录在汇总和每轮 checkpoint 的
`input_pipeline` 中，与模型/loss 的 `joint_config` 分开，不阻止旧 checkpoint
续训。优化保持归一化、训练目标、被消费样本顺序和每次更新配一批 head 的规则；
不会自动改变 batch size、学习率或 loss 权重。实际提速取决于磁盘、CPU 与 GPU
占比，需对相同 batch size 实测。只对新进程生效；运行中的任务保持原行为。
若中途停止，仍只能从最后完整保存的 epoch 恢复，不保存预取队列或轮内进度。

## 补配已有数据的序列 manifest

新数据通过[统一制作入口](prepare_dataset.md)一次完成。下面仅用于已有长度集补配，
不重新划分 read；已有 sequence 目录时另选新目录。

在项目根目录运行。以下路径是示例：`metadata/experiment/length/manifest.tsv` 换成已有
小型 head–Poly manifest；BAM、参考相对于 data root，其他路径相对于 work root。
所有输出目录必须是新目录。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
src/bonito/.venv/bin/python -m holypoly.datasets.prepare_sequence \
  --config configs/local.yaml \
  --manifest metadata/experiment/length/manifest.tsv \
  --dorado-bam dorado_calls/poly2p5per/dorado_basecalls.bam \
  --reference fixed_len_ref.fa \
  --output-dir metadata/experiment/sequence \
  --max-records 100000 --dry-run
```

去掉 `--dry-run` 才会扫描和生成文件。dry-run 仅读取 manifest/参考及文件元数据，
不扫描 BAM、不加载权重、不读 POD5 信号。

默认最多扫描前 100,000 条 BAM 记录。若需覆盖小 manifest 在完整 BAM 中分散的
read ID，显式指定 `--max-records 0` 全量扫描一次，仍只为已有 ID 制作序列标签。
当前 poly2p5per BAM 约 3.12 GiB；全扫可能需数分钟至数十分钟，使用 CPU，
不读 POD5 信号、不用 GPU。1400 个候选的 metadata 通常为几 MB。
有界扫描只检查已扫描前缀内的重复 primary，且可能受 BAM 顺序影响。

输出 `sequence_manifest.tsv`、`audit.tsv`、`summary.json`。先看 accepted 数量、
split_counts 和失败原因；至少需有 train 和 validation 的 accepted read 才能训练。
head 筛选不会删除或改动原来的长度样本。

## 训练、测试与绘图

```bash
GPU_ID=0 bash scripts/run_joint_training.sh --dataset-dir metadata/experiment --dry-run
```

去掉 `--dry-run` 开始训练，选定的物理 GPU 在进程内为 `cuda:0`。对已有配套表也可以
按下面的形式传入长度和序列 manifest。
训练 batch 默认 32，`EVAL_BATCH_SIZE` 可单独控制末尾 test 推理；不设置时继承
显式的 `BATCH_SIZE`，两者均未设置时 test batch=4，保持已有行为。
可用环境变量覆盖：

```bash
GPU_ID=0 EPOCHS=5 LAMBDA_BASECALL=0.1 ENCODER_LEARNING_RATE=0.00001 \
bash scripts/run_joint_training.sh \
  metadata/experiment/length/manifest.tsv \
  metadata/experiment/sequence/sequence_manifest.tsv
```

三项 loss 已默认启用；显式记录权重的命令示例为：

```bash
STATUS_SUPERVISION=1 LAMBDA_LENGTH=1 LAMBDA_STATUS=1 LAMBDA_BASECALL=0.1 \
GPU_ID=0 EPOCHS=5 \
bash scripts/run_joint_training.sh \
  metadata/experiment/length/manifest.tsv \
  metadata/experiment/sequence/sequence_manifest.tsv
```

脚本环境变量分别映射到 `--supervise-status`、`--lambda-length`、
`--lambda-status`、`--lambda-basecall`；`HUBER_DELTA_NT` 对应 `--huber-delta-nt`。
所有设置进入日志、run summary 和 checkpoint。旧两项 loss 的 run 不会被改写。

### 门控积分与局部速度表

新训练有配套局部速度时默认选 `tcn` 和 `gated_rate_integral`。可在
`configs/local.yaml` 将已审核的 96-base 普通窗口表配给长度清单。键和值都相对于
work root。

```yaml
joint_training:
  s_local_manifests:
    metadata/experiment/length/manifest.tsv: metadata/timing/timing_reference.tsv
```

联合训练和随后测试会按长度清单查表，并校验来源和表的 SHA256。显式
`--s-local-manifest`（脚本 `S_LOCAL_MANIFEST`）优先。长度清单内每条 read 都有
`s_local` 时也可直接使用门控积分。续训省略头类型时从 checkpoint 读取，外部速度表
须与保存的来源一致。显式选择 `--length-head-type sum_mean_duration` 可以做 MLP 对照。

### 0 nt 长度回归权重消融

独立联合训练入口支持 `--zero-nt-length-weight`，默认 1 保持原行为。设为 0
时，`zero_nt` read 继续参与 status CE，但不贡献长度回归梯度；非零 read
的长度权重不变。加权长度 loss 仍除以原来的非 failure read 数，不按权重和
或正样本数重新归一化。非默认权重要求开启 status 监督，以使用显式的
`zero_nt` 状态。该开关不改变标称弱标签、推理输出或评估指标。

从历史 checkpoint 切换权重，必须显式加入
`--allow-zero-nt-length-weight-change`。使用新 run-id 和 `--resume-from`
保留原实验及 optimizer 状态；变更记录写入 `zero_nt_length_weight_changes`，
同时保存在日志、运行汇总和 checkpoint 中。旧 checkpoint 缺失此字段时按 1
处理；后续严格续训必须再次传入相同权重。

单轮机制对照可从第 3 轮分支，设置 `--epochs 4 --zero-nt-length-weight 0`，
其余数据、batch、LR、status 策略及 loss 权重与普通续训对照一致。
固定比较新分支的 `heads.epoch_0004.pt` 与普通对照的第 4 轮，不根据留出
test 选择 checkpoint。自动 validation 最佳模型仍可能是继承的旧 epoch。

### TCN status 梯度隔离对照

`--isolate-status-gradients` 是默认关闭的实验开关。启用后，仅在两个现有
`status_classifier` 的输入处 detach pooled features：status CE 仍计算并训练这两个
分类器，但不更新两支 TCN 或共享 encoder。length 和 basecalling 的 loss、权重、
梯度路径保持原样。forward 数值、pooling、参数名、state dict 和推理解码接口不变。
该开关要求 TCN heads 且开启 status 监督，不等于冻结全部 encoder 或长度分支。

从旧 checkpoint 切换策略时，还需显式加入 `--allow-status-gradient-change`。
推荐通过 `--resume-from models/<parent>/heads.epoch_NNNN.pt` 和两个新的 run-id
创建配对分支，恢复相同模型、optimizer 和随机状态。两组保持相同数据、batch、
LR、loss 权重和总 epoch，仅 B 组启用隔离；A 组使用
`--no-isolate-status-gradients`。`--epochs` 是累计总轮数。

普通训练不记录额外策略键，保持历史 checkpoint 兼容；隔离策略进入每轮
`joint_config`。切换的 epoch、global step、前后策略和时间保存在
`status_gradient_changes` 中，并写入日志、汇总和 checkpoint。后续 `--resume`
必须继续传入匹配的隔离开关；没有明确允许时，恢复检查会拒绝切换策略。
shell 入口对应 `ISOLATE_STATUS_GRADIENTS=1 ALLOW_STATUS_GRADIENT_CHANGE=1`。

也可使用配对启动器，继承源实验已记录的数据、速度表和模型/loss 参数，统一覆盖
LR、batch 与 epoch。启动器固定源码路径并打印实际 joint 入口，先预检两组，再在
同一 GPU 上顺序训练，避免交互 shell 函数中的相对路径加载其他版本：

```bash
src/bonito/.venv/bin/python -B scripts/run_status_gradient_ablation.py \
  --config configs/local.yaml \
  --resume-from models/<parent>/heads.epoch_0003.pt \
  --run-prefix <new-pair-prefix> --gpu-id 0 \
  --epochs 5 --batch-size 32 --dry-run
```

移除 `--dry-run` 后创建 `<new-pair-prefix>-A` / `-B`。默认 head/encoder LR 为
`1e-4 / 1e-6`，可显式覆盖。`--arm B` 可仅启动隔离组。若长度 batch 与源 checkpoint
不同，必须显式传入 `--allow-batch-size-change`。启动器不自动执行长度测试或绘图。

该对照检验 status 梯度对共享特征的影响。0 nt 长度 loss 仍可推动门控关闭，
因此隔离不保证长长度偏差改善。用 validation 分长度报告负样本状态误报、
正样本误判零和原始长度偏差；留出 test 不参与阈值或 checkpoint 搜索。

`INITIALIZE_FROM` 可选；须为匹配 sum/Huber、hidden size、delta、Bonito 配置的冻结
checkpoint，重新创建 optimizer。必须确认它只使用当前 train split 训练过，不能用
当前 validation/test read 训练过的模型；旧 checkpoint 不含足以自动证明这一点的
数据来源。未指定时从原 Bonito 权重和新随机长度头开始。
初始化允许改变 loss 权重；长度 loss 定义及 delta 必须匹配，源 checkpoint
的 loss 配置也记录到初始化信息。它是新实验，epoch/global step 重新计数。

每个长度 batch 配一个独立打乱的 head batch，短 loader 循环重读。
因此每轮可能未用完所有 accepted head read；日志记录调用数和唯一 read 数。
validation/test 遍历各自全部 accepted head，序列逐条 forward，避免批量 padding
进入 CRF loss。完整实验会反复读取所选 POD5 read，预计耗时可能为小时级；
部分 encoder backward 比冻结训练占用更多显存，应先用小 manifest。

新实验会创建新的 `models/<run>`、`logs/<run>`、`results/training_evaluation/<run>` 和 pipeline 日志：

- 训练前保存 head validation 的原始 CRF loss/解码编辑率作为 baseline。
- 每轮保留完整 checkpoint；按 validation 长度偏差最小选择最佳轮次。
- 对最佳轮次执行原长度 test；有 head test 样本时同时导出其 CRF/编辑率。
- 绘制训练曲线、CRF/参考编辑率曲线和长度 test 图。

启用 status 后，训练日志中的 `status_loss`、`status_accuracy` 应有有效数值；
location loss 仍为 0。测试 `summary.json` 增加 `status_metrics` 和
`status_metrics_by_nominal_length`：混淆矩阵、0 nt 假阳性比例、正样本误判为零比例、
正样本召回及被判 failure 的比例。分母为成功预测且有对应弱标签的 read，
输入/预测失败另计。检查 20 nt 组是否被过度判零，100/150 nt 回归是否恶化。

`predictions.tsv` 新增 shared present/zero/failure 三项概率，方便后续只用 validation
选择阈值。当前状态决策使用 shared logits 的 argmax，不自动选阈值或强制判零。
原始 `regression_length_nt` 继续驱动所有长度指标；旧 `decoded_length_nt` 使用单独
length status 分支，不等同于共享状态解码，不应混作联合状态的最终长度结果。

完整 checkpoint 预计每份约 0.4 GiB，5 轮含 latest 约 2.4 GiB，另留临时文件空间。
实际大小以运行结果为准。新目录已存在时拒绝覆盖。

脚本支持续训并在结束后自动完成最佳模型的长度测试和绘图。设置 `RESUME=1`
或追加 `--resume`，同时必须显式指定原 `EXPERIMENT_ID`。`EPOCHS` 是目标总轮数，
必须大于最后保存的 epoch。恢复使用原模型、数据和 loss 配置。

```bash
RESUME=1 EXPERIMENT_ID=<existing-joint-run> \
GPU_ID=0 EPOCHS=10 BATCH_SIZE=32 \
STATUS_SUPERVISION=1 LAMBDA_LENGTH=1 LAMBDA_STATUS=1 LAMBDA_BASECALL=0.1 \
bash scripts/run_joint_training.sh \
  metadata/experiment/length/manifest.tsv \
  metadata/experiment/sequence/sequence_manifest.tsv
```

续训不能同时指定 `INITIALIZE_FROM`；恢复原模型、optimizer、epoch 和 global step，
追加原 `train.jsonl`，继续保存每轮快照并更新 latest checkpoint 和运行汇总。
沿用完整历史 validation 选择最佳模型，最佳轮次不一定是最新一轮。
旧测试和图表不覆盖，新输出放在：

```text
results/training_evaluation/<run>/resume-<时间>-<PID>/
├── test-best-validation/       # 新长度测试结果及 plots/
└── training-plots/            # 含全部历史 epoch 的曲线
logs/<run>-pipeline-resume-<时间>-<PID>/pipeline.log
```

续训也支持 `--dry-run`（可与 `--resume` 任意排序），只执行恢复检查，
不创建新的 pipeline、测试或图表目录。训练或测试失败时停止，不继续后续步骤。
已经训练结束且只需补测/补图时，不要通过增加 epoch 来触发此流程，
应单独运行 `holypoly.training.evaluate` 和 `scripts/plot_training.py`。

只需要续训、不需要后续长度测试和绘图时，可使用独立入口：

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src src/bonito/.venv/bin/python \
  -m holypoly.training.joint_command \
  --config configs/local.yaml \
  --manifest metadata/experiment/length/manifest.tsv \
  --sequence-manifest metadata/experiment/sequence/sequence_manifest.tsv \
  --run-id <existing-joint-run> --epochs 10 --resume
```

不要用旧冻结训练命令续训 joint checkpoint。恢复会检查 joint/loss 配置、数据哈希、
完整日志和 baseline；不覆盖旧 epoch 快照。断电发生在日志/快照发布中间时，可能
需要人工核对二者再恢复，程序不会自动删除冲突记录。原 epoch 的 head test 文件保留。
三项 loss 实验续训保持 status 开启和原有权重参数；不能把旧两项 loss
实验直接按三项 loss resume。旧两项续训显式加 `--no-supervise-status`。

从历史 epoch 降低学习率继续训练时，使用 `RESUME_FROM` 创建独立分支：

```bash
RESUME=0 INITIALIZE_FROM="" \
RESUME_FROM=models/<parent-run>/heads.epoch_0005.pt \
EXPERIMENT_ID=<new-branch-run> EPOCHS=8 BATCH_SIZE=32 \
HEAD_LEARNING_RATE=0.0003 ENCODER_LEARNING_RATE=0.000003 \
bash scripts/run_joint_training.sh \
  metadata/experiment/length/manifest.tsv \
  metadata/experiment/sequence/sequence_manifest.tsv
```

其余模型、loss、seed 等参数沿用源实验。独立入口对应
`--resume-from models/<parent-run>/heads.epoch_0005.pt --run-id <new-branch-run>`。
不能同时使用 `--resume` 或 `--initialize-from`；源文件必须是 work root 下
`models/<run>/heads.epoch_NNNN.pt` 的历史快照，新 run 的模型、日志和结果目录
必须均不存在。恢复完整 optimizer、epoch、global step 和随机状态；从第 5 轮
分支且 `EPOCHS=8` 时只训练第 6–8 轮。学习率仍默认允许调整。

新分支独立复制第 1–5 轮快照、所选快照作为 latest、前五轮日志和原序列 baseline，
不继承源实验的第 6 轮及以后。快照采用文件复制，不使用硬链接；源实验保持原样，
历史最佳模型可在新分支中直接评估。每个快照约 0.34 GiB 时，分支准备约复制
2 GiB，另需后续轮次和 latest 的空间；预检 JSON 的 `branch_origin.copy_bytes`
报告实际复制量。`--dry-run` 只读验证，不复制、不创建新目录、不访问原始信号。
来源路径、父 run、分支 epoch 和 global step 保存为 `branch_origin`，写入
运行汇总和后续 checkpoint，普通 `--resume` 会保留该来源记录。
创建成功后继续这个分支，用其新 ID 和 `RESUME=1`，清空 `RESUME_FROM`。

续训默认允许改变长度训练的 batch size，直接设置新值即可：

```bash
--resume --epochs 8 --batch-size 64
```

默认允许改变 `--batch-size`、`--head-learning-rate` 和
`--encoder-learning-rate`。可用 `--no-allow-batch-size-change` 要求长度 batch
size 严格匹配。
保留 `--allow-batch-size-change` 作为兼容写法，无需显式添加；新训练不受此设置影响。
保留已有 optimizer 动量及 global step，不自动缩放学习率。
旧 epoch 快照和历史日志保持原样，新 epoch 的 `joint_config` 记录实际 batch size；
checkpoint 与运行汇总中的 `length_batch_size_changes` 记录变更发生的 epoch、
global step、原值、新值和时间。
最佳 checkpoint 的配置以其所属 epoch 为准，可能仍是变更前的旧 epoch。

改变 `--sequence-batch-size` 时追加 `--allow-sequence-batch-size-change`。
脚本使用 `SEQUENCE_BATCH_SIZE` 和 `ALLOW_SEQUENCE_BATCH_SIZE_CHANGE=1`。
普通续训和从历史轮次创建分支都支持该选项。变更记录在新轮次日志、运行汇总和
checkpoint 的 `sequence_batch_size_changes` 中。每次长度更新配一批 head 序列，
该批的序列 loss 按样本数取均值，样本逐条执行 forward 和 backward。

调整学习率直接在原续训命令中设置新值，例如：

```bash
HEAD_LEARNING_RATE=0.0003 ENCODER_LEARNING_RATE=0.000003 RESUME=1 \
EXPERIMENT_ID=<existing-joint-run> EPOCHS=10 \
bash scripts/run_joint_training.sh \
  metadata/experiment/length/manifest.tsv \
  metadata/experiment/sequence/sequence_manifest.tsv
```

保留原命令中其余模型和 loss 参数。恢复 optimizer 后，按命名参数组设置本次命令
请求的基础学习率，保留 Adam 动量等历史状态。基础学习率与保存的配置一致时，
直接恢复 optimizer 中的实际学习率。省略学习率参数时使用 CLI/脚本的默认基础值，
续训时请显式传入原先使用的非默认学习率。日志、checkpoint 和运行汇总中的
`learning_rate_changes` 记录手动变更前后的基础学习率、最后完成的 epoch、
global step 及时间。`joint_config` 记录配置的基础学习率。
默认开启 `--allow-learning-rate-change`；独立入口用
`--no-allow-learning-rate-change`，脚本用 `ALLOW_LEARNING_RATE_CHANGE=0` 恢复严格
学习率匹配。严格匹配只检查本次请求与最新 checkpoint，允许历史中存在已记录的变化。

当前每次长度更新使用一批 head 序列监督。以 28000 条长度训练样本为例，
batch 从 8 改为 64 后，每轮更新从 3500 次降为 438 次；head batch=1 时，
每轮序列监督样本数也相应从 3500 降为 438。该选项不自动补齐序列监督量，
因此它不是原 batch 配置下完全等价的训练，需继续检查验证集长度和序列表现。

续训可先加 `--dry-run`：读取两份 manifest、日志、运行汇总和 checkpoint 的
CPU mmap 元数据，检查 batch/学习率变更和历史一致性；不加载模型到 GPU、不读 POD5
信号、不写实验文件。实际恢复时仍会检查 loss、模型结构及 optimizer 状态。

### 早停与自动降学习率

联合训练可分别启用早停和基于验证集长度 MAE 的降学习率。两项在新实验中默认关闭。
例如在原训练命令前设置以下环境变量，最多训练 20 轮，连续 2 个验证 epoch 无显著
改善时将两组学习率乘 0.5，连续 5 个验证 epoch 无显著改善时结束训练。

```bash
GPU_ID=0 EPOCHS=20 EARLY_STOPPING_PATIENCE=5 LR_PLATEAU_PATIENCE=2 \
LR_PLATEAU_FACTOR=0.5 LR_PLATEAU_MIN_SCALE=0.01 VALIDATION_MIN_DELTA_NT=0.05 \
bash scripts/run_joint_training.sh --dataset-dir metadata/experiment configs/local.yaml
```

直接调用联合训练入口时使用 `--early-stopping-patience`、`--lr-plateau-patience`、
`--lr-plateau-factor`、`--lr-plateau-min-scale` 和 `--validation-min-delta-nt`。
改善须大于 `validation_min_delta_nt`，首次验证建立比较基准，每次显著改善重新计数。
降学习率后早停仍按连续无改善轮数计数。两组最低率为各自基础学习率乘最低比例。
触发早停的轮次完成日志和 checkpoint 保存，随后从已完成轮次中按最低验证 MAE 选模。

checkpoint 保存 `validation_control` 的设置、MAE 基准、连续轮数和学习率比例。
续训或创建历史分支时继承省略的设置，将任一 patience 显式设为 `0` 可关闭对应功能。
修改设置或手动改变基础学习率时，从续训后的第一次验证重新计数。保持基础学习率时
沿用已保存的实际学习率。训练日志中的 `learning_rates` 与 `next_learning_rates`
分别记录当轮和下一轮的实际学习率，运行汇总记录 `completed_epoch` 和 `stop_reason`。

## 如何判断收益

与使用相同 split 的冻结 sum/Huber baseline 对照：检查 0/100/150 nt 的预测偏差、
整体弱标签偏差及 ±10 nt 比例，同时比较训练前后的 head validation CRF/编辑率。
若长度改善而 head 编辑率明显变差，优先降低 encoder LR 或减少解冻层数，
必要时提高 basecall 约束，再用 validation 选择。
权重影响方向需结合实际梯度和验证曲线判断，不能仅比较两个 loss 数值。

head 编辑率只表示被筛选的 head 片段与参考的一致程度，不代表整条 read 的正式
basecalling 准确率；head 监督也不保证能解决同聚物长度估计或长 Poly 低估。
不同构建的 head 可能不同，仍需后续独立批次验证。

已验证合成输入上的标签坐标、split、梯度、checkpoint、原生 CRF 和解码链路；
真实小 manifest 通过 metadata dry-run；默认三项 loss 的开关及旧两项显式关闭
有合成验证。合成测试不证明其能改善 0 nt 假阳性或长度估计。

关键实现：`datasets/prepare_sequence.py`、`training/sequence_data.py`、
`models/joint_model.py`、`training/joint_engine.py`、`training/joint_command.py`。

## 可选时长参照

`USE_TIMING_REFERENCE=0` 为默认值；启用时需配套、独立制作的参照表和新实验。
完整命令及限制见[通用窗口时长参照](timing_reference.md)。
