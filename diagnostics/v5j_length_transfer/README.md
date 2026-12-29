# V5-J · 速度校准与冻结特征的跨长度验证

在仓库根目录使用已有的 `src/bonito/.venv`。从正式 V5-I `all` 结果出发，
复用 V5-D 的 D4 端点和原验证集。仅执行离线诊断，不更新模型、数据集、
坐标、训练 loss 或标签，不访问 test。旧版入口仍可使用。

## 命令

先在本机设置 `HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`，或填写
`configs/local.yaml`。环境变量优先。目标机器需要可访问历史结果、
缓存和 D4 权重，Git 仅同步代码。可用 `--config` 指定配置。

```bash
export GPU_ID=0
diag=diagnostics/v5j_length_transfer/run.sh
src=v5i-20261229T063309Z
name="v5j-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认仅预检，`--run` 才会写入。每次使用新名称，输出在
`<work_root>/<results_dir>/v5j_length_transfer/<name>/`。完成标志为
`complete.json`，含结果摘要的 SHA256。运行中出错可查 `failure.json`。
预检查历史结果表、输入路径、文件属性和目标目录。运行才校验要加载的
特征、信号缓存和权重内容。

也可单独指定 `p0` 至 `p5`。分组运行时 P3、P4 共享一次回放。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --run
bash "$diag" gpu --source "$src" --name "$name-gpu" --run
```

- `cpu` 覆盖 P0、P1、P2、P5。复用 6,996 条验证归档，P5 增读约
  28.3 MiB 的 V5-C T1 特征。单独跑这些项目时无需 GPU，不接受 `--smoke`。
- `gpu` 覆盖 P3、P4。沿用 V5-I 的种子和完整批次，七个标称长度各取
  16 条做小样本，各取 128 条做正式回放。共 112 或 896 条，7 或 56 个批次。
  `all --smoke` 只减少这两项的回放量。P3、P4 共用同一批特征。
- 每轮包含 GPU 的运行涉及约 3,405 MiB 的历史缓存及 343 MiB 权重。
  加上校验和重新读取，两轮合计预计 9–16 GiB 逻辑读取。建议预留
  1 GiB 外部空间和单卡 12 GiB 显存。按 V5-I 的回放速度估算，
  RTX 3090 小样本约 1–2 分钟，正式约 1–4 分钟，受磁盘和首次加载影响。

## 读表

每项有 `pN_reads.tsv`、`pN_summary.tsv`。按标称长度汇总见
`pN_by_length.tsv`。先看 `p5_candidates.tsv` 中双留出的净命中变化、
100 nt、150 nt 和长时长短 Poly 的变化，再查看各阶段的证据。

| 阶段 | 问题和主要输出 |
|---|---|
| P0 | 逐个留出正标称长度，在其余长度选择阶跃或连续速度方案。看 `p0_folds.tsv` 中移除 150 nt 后的策略。另列 V5-I 已观察到的固定 304 帧和 288±32 帧、最大权重 0.5 的参照。两项固定参照受历史结果影响。 |
| P1 | 按文件留出，比较六种速度方案。看 `p1_by_speed.tsv` 中 100 nt 的变化是否集中在特定速度可靠性组。 |
| P2 | 检查标称 20–100 nt 且候选至少 304 帧的 82 条记录。复用 V5-I 的 P0、P1 实际留出预测。对照相同标称长度的较短候选和至少 304 帧的 150 nt 候选。看 `p2_by_speed.tsv`、`p2_by_risk.tsv`，缺失证据保留为 NA。 |
| P3 | 冻结特征判零。按校准折求两类质心方向和阈值，比较 T1、T8、T12、T18、T1 与各深层联合，以及帧数和速度归一化时长。联合时按折内总方差平衡各层。得失对照同折 T1。 |
| P4 | 仅评价正长度，比较 D4、原始时长换算、帧数、速度归一化时长和连续特征探针。按折中心化，每块总方差归一，联合块等权。线性岭回归系数固定为 1，截距无惩罚，输出下限为 0，不按长度类别取整。常规得失对照 D4，`p4_vs_duration*.tsv` 单独对照同折校准的时长探针。 |
| P5 | 在全量归档上按文件及文件与长度双留出，分别重算 T1 判零和速度选参。基准为同折 T1 加 D4 原速度。查看 `p5_status.tsv`、`p5_zero_folds.tsv` 和 `p5_candidates.tsv`。候选表只比较正长度，按命中数和平均绝对偏差排序。 |

## 校准和限制

- D4 的局部速度已经过可靠性修正。固定 Gate、α，沿用 V5-I 的对数域速度
  融合网格。仅用校准折内成功的正长度记录选参，先最大化 ±10 nt 命中数，
  再最小化平均绝对偏差。仍并列时沿用网格顺序。
- `native` 为原速度，`step` 为阶跃，`ramp` 为连续斜坡。
  `stratified` 在 stable 和 variable 两组各选斜坡，缺少校准记录时用整折策略。
  `reliability` 将额外融合权重乘以 1 减去原可靠性权重。
  `no_increase` 在原速度高于训练中位数时禁用额外融合，防止进一步放大估计。
  P0、P1 直接比较回归输出，P5 叠加 T1 判零，failure 始终单列。
- `leave_file_and_length_out` 的校准集剔除目标文件的全部记录和所有文件中
  目标长度的记录，评价两者交集。0 nt 只做文件留出，以保留判零校准所需的
  负例。每种方案每个协议内只评价一次同一 read。汇总中的子组可重叠。
- `within10` 是命中数量，`gained` 和 `lost` 是相对于同一批基准的命中得失。
  `mean_abs_gain_nt` 为基准平均绝对偏差减去当前方案平均绝对偏差，正值表示改善。
  P2 的 `over50` 为高估超过 50 nt，`abs_gt50` 为绝对偏差超过 50 nt。
- 这些留出限制只适用于离线校准。D4 原训练包含 150 nt，验证集已用于设计
  实验。全部结果衡量与构建标称弱标签的一致性，无法证明逐 read 真实准确率、
  独立泛化或超过 150 nt 的外推能力。
