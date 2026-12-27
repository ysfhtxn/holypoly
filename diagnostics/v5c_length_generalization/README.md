# V5-C 第十阶段 · C2 长度校准与跨长度验证

使用第九阶段完整验证归档和第八阶段 Transformer 第一层特征。仅用 CPU
拟合离线校准规则，保留原训练、标签、计时定义和解码流程。所有长度误差均相对
构建标称弱标签。基础模型 C2 训练上限为 150 nt。这里的留出仅约束校准器，
无法证明新批次、逐 read 真实长度或超过 150 nt 的表现。

## 运行

将本目录随代码同步到保存已有结果的机器。在仓库根目录执行，沿用本机的
`configs/local.yaml` 或环境变量 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。
需要 `src/bonito/.venv`。不用设置 GPU，不读原始信号、权重或训练 manifest。

```bash
diag=diagnostics/v5c_length_generalization/run.sh
src=ceiling-20261227T092344Z
early=validation-20261227T072748Z
name="generalization-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --early-source "$early" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --early-source "$early" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --early-source "$early" --name "$name" --run
```

预检无输出文件。小样本按文件、标称长度和第七阶段校准角色各取前 4 条，
共 336 条，重新拟合，仅用于流程检查。正式版分析全部 6,996 条验证 read。
三步均核对已使用的第九阶段文件摘要以及第八阶段判零结果。每步使用约
76 MiB 外部归档，包含哈希检查约 150 MiB 逻辑读取。预计三步合计约 1–2 分钟，
建议预留 150 MiB 外部空间。实际时间取决于存储和 CPU。

输出在 `<work_root>/<results_dir>/v5c_length_generalization/<name>/`。
每次写入需要新目录。先检查 `complete.json`，再查看 `p0_summary.tsv` 到
`p5_summary.tsv`。运行中断查看 `failure.json`。单项重跑可把下例的
`p1` 改为 `p0` 至 `p5` 中任意一项。P1–P5 可省略 `--early-source`。

```bash
stage=p1
bash "$diag" "$stage" --source "$src" --early-source "$early" \
  --name "$name-$stage-$(date -u +%Y%m%dT%H%M%SZ)" --run
```

## 输入和判零复核

- `--source` 指向第九阶段正式 `all` 结果。验证完成记录、计划和 P0–P4
  逐 read 表的 SHA256、read ID、模型状态和计时信息。正式校准运行逐条复核
  第九阶段原始速度下的两种分箱结果。
- `--early-source` 指向第八阶段保存 `early_features.npz` 和 `p1_reads.tsv`
  的主运行。单独补跑 P5 的目录不包含这两份文件。主运行在 P5 中断，
  缺少总完成记录。入口允许单独复核已产出的 P1，检查共同的第七阶段来源、
  完整计划、ID 顺序和全部文件折，再用第一层向量重新计算每折质心方向与阈值。
  判定逐条一致且分数和阈值绝对差均不超过 1e-4 才继续。保存本次输入摘要和
  复核记录。若存在完整回执，还会核对回执中的文件摘要。

## 六项诊断与指标

P0–P3 使用 `nominal_mae`、`nominal_bias`、`within1/5/10` 及配对增减。
`within10` 为 [0,1] 比例，`gain_pp` 为相对同一协议下 `local_native`
的百分点变化。failure 保留，计入未命中，均值误差排除无效输出。
`*_by_length.tsv`、`*_by_file.tsv`、`*_by_speed.tsv` 和 `*_by_tier.tsv`
分别检查长度、文件、速度可靠性和质量层级。各协议单独计分。

| 阶段 | 主要核对项 |
|---|---|
| P0 | 逐文件留出，判零覆盖长度。看 `cohort=all` 的 `local/native` 与 `local/bin_duration`，同时核对漏零和误判零。另报正长度组与零组。 |
| P1 | 正长度比较 `leave_file_out` 与 `leave_file_and_length_out`。后者还从其他文件的校准样本中移除当前评估长度档。 |
| P2 | 比较局部速度 `local` 和可靠性修正 `reliable`，分别重估剩余的 α 倍率。同一折的速度分箱输入保持一致。 |
| P3 | 对比中位数分箱和连续岭回归。分别查看包含与去掉有效帧数的对照，重点看双重留出时的结果。 |
| P4 | 扫描 0 nt 长度权重 0、0.1、0.25、0.5、0.75、1 及原值。看 `net_sum`、`descent_alpha` 和 `balance_weight`，另按文件汇总。 |
| P5 | 150 nt 有符号偏差分解，查看 `p5_methods.tsv`、`p5_transitions.tsv` 和逐条记录，区分持续时间上限、速度敏感及 Gate 抑制。 |

P0 按文件分别校准判零和长度，使用同一个留出文件。原模型 failure 优先，
第一层判零输出 0，判存在则保留长度预测。P1–P3 仅统计 5,998 条标称正长度，
使用连续回归值，不覆盖判零。双重留出按标签划分评估组，推断倍率只用可观测特征。
每条正长度 read 在每种协议内仅评估一次。拟合仅使用其他文件中有效、预测大于零
的正长度记录。每折训练文件、长度、分箱和系数见 `calibration_folds.tsv`。

- `native` 沿用原 α。`bin_signal` 和 `bin_duration` 沿用第九阶段的中位数
  分箱及稀疏回退，后者多用有效帧数。可靠性修正后的倍率基于修正后的预测重新拟合。
- `ridge_signal` 使用 log 速度分母、速度对数标准差和平台覆盖率。
  `ridge_duration` 增加 log 有效帧数。用校准折均值和标准差标准化，
  目标为 log(标称长度 / 当前回归值)。目标和预测对数倍率都限制在校准折
  的 1%–99% 分位区间。固定岭系数 `--ridge 10`，截距不惩罚。
- P4 仅缩放已有 Huber 长度项对 log α 的导数，保持模型参数固定。正总梯度
  对应梯度下降倾向减小 α。平衡权重仅表示此验证集的局部抵消点，不推断训练最优权重。
- P5 依次以训练中位速度全开长度 M、原速度全开长度 A 和原回归 L 为参照。
  有符号偏差满足 `L - 150 = (M - 150) + (A - M) + (L - A)`。
  第一项包含固定 α 和参考速度的影响。该顺序下的代数分解无法证明物理截断、
  真实 Poly 内部速度或精确边界。边界证据缺失单列。
