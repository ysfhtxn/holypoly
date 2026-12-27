# V5-C 第九阶段 · 长度积分上限与 α 校准

CPU 离线诊断，C2 为主，C5 为对照。以第八阶段**成功的 P5 补跑**为入口，
沿完成记录核验第七至第五阶段和 V5-B 的计时表。无需第八阶段中断目录。
不读信号、模型权重或训练 manifest，不训练，不评估 test，不改生产解码。

## 在运行机器执行

从仓库根目录启动。使用 Bonito 子项目现有的 Python 环境。配置
`configs/local.yaml` 或导出本机的 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT`，环境变量优先。保留原有外部结果树。

```bash
diag=diagnostics/v5c_length_ceiling/run.sh
src=validation-p5-20261227T074554Z
name="ceiling-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认预检，不创建输出。仅指定 `--run` 才写入新目录。正式版默认分析
6,996 条 validation read，小样本在各文件、标称长度和原校准角色内按归档
顺序取前 4 条，共 336 条。两种规模均校验全部输入归档和 320 条已有梯度记录。
每次约 22 MiB 输入，含校验约 45 MiB 逻辑读取。预计三步合计 20–60 秒，
建议预留 150 MiB 外部空间。无需设置 GPU。

只重跑单项时，将下例的 `p3` 替换成 `p0` 到 `p5` 之一，使用新的名字。

```bash
stage=p3
bash "$diag" "$stage" --source "$src" --name "$name-$stage" --run
```

输出位于 `<work_root>/<results_dir>/v5c_length_ceiling/<name>/`。
先检查 `complete.json` 和 `p0_summary.tsv` 至 `p5_summary.tsv`，再看
各长度组及逐 read 表。写入中断时检查 `failure.json`。小样本只验证流程。

## 统计口径

所有偏差和容差比例都相对于构建标称弱标签。各项使用连续长度回归输出，
保留模型的原始状态，不在判零时把回归值替换为零。零组和非零组分开。
模型预测 failure 在长度对照中单列，偏差统计将它排除，容差比例将它计作
未命中。P4 延用长度损失的参考标签掩码，预测状态不改变已知标签的损失。
上限表示固定候选、计时和参数下的数学约束。现有归档无法确认真实逐 read
长度、实际 Poly 内部速度、精确边界或真实缺失量。

- **P0 积分上限**。两个终点均为 β=0、无退出偏置。令 T 为有效帧数，
  s 为按模型配置截断后的 samples/nt。连续回归为 `6α × sum(Gate) / s`，
  所有 Gate 全开时上限为 `6αT / s`。末帧不足 6 个样本仍计入一帧。
  `ceiling_short` 表示上限低于标称值减 10 nt，`gate_under` 表示上限可达
  但预测仍低于容差下界。`required_*` 是根据标称值反推的容差下限条件，
  仅用于诊断。
- **P1 计时替换**。固定 Gate 和 α，比较原 s_local、起点前最近两窗、起点前
  所有合格窗中位数、全 read 调用区间、训练中位数和按离散度收缩的计时。
  前置窗口不足时沿用归档回退标记。查看 `p1_by_ceiling.tsv` 中的
  `released`、`released_and_hit` 和 `newly_limited`。分母越大表示每 nt
  占用越多样本。`local_slower` 表示原分母高于替代值的条数。
- **P2 时长与边界**。按原始样本 0-based 左闭右开区间核对暂定平台，
  分列两端空隙与内部空隙。无平台保留缺失。计算全开时达到容差下界所需的
  最少额外样本数。如果需要 K 帧，最低总样本数为 `6 × (K−1) + 1`。
  `effective_ms` 使用积分等效样本数，保留末帧的完整权重。
  `still_short_at_train_median` 统计原本受限且替换为训练计时中位数后仍受限
  的样本。边界风险标记可能重叠，缺失计数单列。
- **P3 自适应 α**。同时报告第七阶段固定校准与评估划分，以及逐 POD5 文件
  留出。每折仅使用校准侧标称正长度、预测有效且回归大于零的记录拟合，
  C2 校准上限为 150 nt，C5 为 100 nt。对照为原 α、α=1 和统一倍率。
  倍率使用校准侧标称长度与原回归值之比的中位数。自适应方案按校准侧
  s 和速度对数标准差的分位数分成 4×2 组，再依次加入平台覆盖率二分和
  帧数三分。少于 `--min-cell`（默认 16）条时回退至上一层倍率。
  各组边界及回退次数见 `p3_folds.tsv`。评估时不查标称长度来指定倍率。
  只验证校准规则在现有 validation 中的表现。原模型可能见过同文件的其他
  训练样本。加入帧数可能利用固定构建长度分布，需要独立数据再验证。
- **P4 α 梯度冲突**。在 Gate 固定时，原加权 Huber 长度项对 log α 的
  单条梯度为长度输出导数乘预测长度。解析结果与第八阶段逐条反向传播的
  记录对照，见 `p4_gradcheck.tsv`。正梯度使梯度下降倾向减小 α，负梯度
  则相反。`opposing` 比较零组和非零组的带符号总和。分别报告全部验证
  样本与训练上限内的样本。验证集等权汇总无法复现实际训练中的批次和优化器。
- **P5 Gate 收益和损害**。以全开为基线，对照原 Gate 积分。
  C5 另报 `odd_template`，其有效质量为 `floor(T/2)`，仅为相位模板。
  `p5_transitions.tsv` 从参考方案的 `reference_band` 转到原模型的
  `band`。查看高估转命中、命中转低估及高估转低估。正的
  `ae_gain_nt` 表示原 Gate 更接近标称值。
