# V5-T Gate 与长度压缩诊断

这轮用 V5-S 已存的验证结果检查一个问题。当输入持续时间更长时，Gate 是否通过
降低覆盖率压缩了预测长度？六个模型分支都参与比较，D10 的训练上限为 100 nt，
D4 的训练上限为 150 nt，各有原版、Pair、Pair + Nearest 三种结构。
只在 CPU 上重算积分。不训练、不更改 loss、不读取 test、信号、权重或训练 manifest。
本轮沿用构建标称弱标签。各项命中数和偏差只能用于诊断，不能当作逐 read 真值准确率。

## 运行

在仓库根目录使用已有的 `src/bonito/.venv`。按运行机设置 `HOLYPOLY_WORK_ROOT`
和 `HOLYPOLY_DATA_ROOT` 或 `configs/local.yaml`。两个目录都需存在，原始数据目录
只用于检查路径安全。源目录为工作目录下的
`results/v5s_gate_trajectory/<source>/`。需要 V5-S 正式 `all` 运行的
`complete.json`、`plan.json` 和六个模型目录中的 `reads_*.tsv`、`gate_*.npz`。
源归档留在外部工作目录，Git 只同步代码。

```bash
diag=diagnostics/v5t_gate_compression/run.sh
src=v5s-20261230T024041Z
name="v5t-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 不加 `--run` 时只读预检。按 SHA256 核对输入，检查模型配置、read 顺序、
  有效帧与坐标、速度、状态、Gate 总量和原始积分。
- `--smoke` 读取 512、896、2048 步的归档，校验后每组保留 16 条共同样本和
  28 条终点样本进行分析，仅验证流程。正式版增加 640、768、1024、1280、
  1536、1792 步，共 9 次观测。
- 正式版每次处理约 98 MiB 的归档表与数组，校验摘要和解析各读一遍。
  本机整套计算和 TSV 内存序列化约 46 秒，峰值常驻内存约 718 MiB，输出约
  404 MiB。包含预检、小样本和正式运行预计 1–3 分钟，建议留 2 GiB 内存和
  1 GiB 工作目录空间。共享磁盘繁忙时可能更慢。
- 输出在 `results/v5t_gate_compression/<name>/`。已有目标或符号链接重定向会被拒绝。
  `complete.json` 表示所选分析已完成。运行中失败可查 `failure.json`，
  重跑请换新名字。输入配置和版本记录在 `plan.json`。

## 六项分析

| 阶段 | 操作 | 关键观察 |
|---|---|---|
| P0 | 逐 read 统计 Gate 概率分布、熵、奇偶帧差异和翻转 | 频繁交替减少后，是否出现大量中间概率帧 |
| P1 | 按标称长度计算持续时间与覆盖率、预测值的 Spearman 相关和对数斜率 | 覆盖率降低是否抵消持续时间增长 |
| P2 | 在 0.3、0.5、0.7 三个阈值二值化，等于阈值时打开 | 硬化能否改善 150 nt 组，同时保持中短组表现 |
| P3 | 保持原 Gate，去除局部 Rate、固定为第 512 步的 α 或固定 Rate 为 1，另测全开 Gate | 比较全局比例、局部修正和 Gate 的作用 |
| P4 | 同一模型分支、同一 read 的各早期 Gate 与第 2048 步 Gate 双向替换 | 保持接收方速度、α 和状态后，长度变化是否随 Gate 转移 |
| P5 | 汇总终点干预和向终点移入早期 Gate 的结果，加入 25%、50%、75% 硬化混合 | 150 nt、历史困难组的收益是否伴随 20–100 nt 损失或 0 nt 背景增加 |

单独复查某项时，沿用上方变量，任选一条。跑过 `all` 后无需再跑以下命令。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

## 读表顺序

1. `archive_check.tsv` 应有 54 行，检查 `max_delta_nt`。小样本为 18 行。
   `overview.tsv` 汇总各阶段关键分组，分阶段明细见 `p*_reads.tsv` 和
   `p*_summary.tsv`。
2. 优先看 `p5_summary.tsv`。对 `scope=endpoint` 比较 `long_net10`、
   `hard_net10`、`short_net10` 和 `new_zero_gt10`。前三项是早期判零后
   ±10 nt 内的净新增命中数，最后一项表示原始回归从 ≤10 nt 变为 >10 nt 的
   0 nt 样本数。配合 `zero_combined_gt10` 看早期判零后还剩多少。
   `p5_metrics.tsv` 按 `raw` 和 `early_zero` 分开列出配对得失。
   failure 保留记录，计入命中率分母，从平均偏差中排除。
3. 比较 512 到 2048 步请只用 `scope=panel` 的 1,204 条共同 read。面板包括
   全部 999 条 150 nt read，其中 199 条历史困难 read 标作 `prior_short`。
   `scope=endpoint` 为第 2048 步完整的 6,996 条验证 read。两种范围相互重叠，
   困难组也包含在长组中，不可相加。P4 和 P5 的跨步替换只在共同面板上进行。
4. 在 `p0_summary.tsv` 查看 `mid`（0.1 ≤ Gate ≤ 0.9）、`entropy_bits`
   和 `flip1`。先按有效帧在每条 read 内统计，再对 read 等权平均。
   `p1_quintiles.tsv` 在相同标称长度内按等效持续时间分五组，同值不拆开。
   在 `p1_summary.tsv` 中，若 `log_gate_slope` 接近 −1 且
   `log_mass_nt_slope` 接近 0，表示覆盖率下降大致抵消时长增长。
   斜率和相关性描述不同 read 之间的关联。它们无法证明单条 read 被延长时的因果响应。

## 积分和区间

令有效帧数为 T，使用归档模型的步幅和裁剪后速度，等效时长为
`D = T × stride / s_used`。它是整个有效窗口的时长折算值。
在固定 Rate 下，`L = α × D × mean(Gate)`。软硬混合将原 Gate 与阈值
0.5 二值化的 Gate 加权相加。全开 Gate 是极端对照，不能当作定位结果。

- `reference=native` 的 Rate 对照使用原始预测作为参照。
  `reference=constant_alpha` 的 Gate 对照先对两侧都固定接收方 α，再比较
  原 Gate 和替换后的 Gate。`reference_nt` 和 `fixed_nt` 是这两侧的长度。
- β=0 时可直接重算。Nearest 分支的 β=0.10，V5-S 只存了局部 Rate 修正总量，
  未保存逐帧 Rate。改变 Gate 后，保留原局部 Rate 的结果只能给出保守范围。
  设原 Gate 为 G，新 Gate 为 H，单位系数 `u = α × stride / s_used`。
  新修正量的绝对值至多为 `β × u × sum(H)`，与原修正量之差的绝对值至多为
  `β × u × sum(abs(H − G))`。两约束相交得到 `lower_nt` 和 `upper_nt`，
  计算中为浮点舍入给 β 预留 1e-6。
- `guaranteed10` 统计整个区间落在标称长度 ±10 nt 内的 read，
  `possible10` 统计区间与该范围有交集的 read。这两个数限制了保留局部 Rate
  时的命中数。`hits10` 报告指定对照的实际计数。固定 α 的结果可能落在保留局部
  Rate 的区间外。不能用这些验证集对照宣称独立泛化性能。
