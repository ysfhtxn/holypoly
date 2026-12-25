# Gate 对中断、延长和边界的响应

本轮 P0–P5 使用已完成的 `v5b_gate_physics` 快速回放作为入口。
原实验和训练代码保持不变。只读外部工作目录中的既有结果，所有新文件写入
`<work_root>/<results_dir>/v5b_gate_context/<name>/`。不访问测试集。

## 运行

在有完整历史归档的机器上，从仓库根目录执行。配置 `configs/local.yaml`
或导出 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。仅加载可信的本地文件。
保留 physics、Block 1、TCN、Gate dependence、length limits、followup、
mechanism 的结果和完成记录。GPU 回放还需要 length limits 下的
`cache/selected_*.npz`、`training/{original,holdout100}/final.pt`。

```bash
export GPU_ID=0
diag=diagnostics/v5b_gate_context/run.sh
src=physics-20261225T083136Z-quick
name="context-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" gpu --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

默认只预检。实际执行用 `--run`，每次换新名字。运行成功看 `complete.json`，
异常看 `failure.json`。预检不创建文件。若只想跑部分实验，使用以下入口，
不要与全套重复启动。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --run
bash "$diag" gpu --source "$src" --name "$name-gpu" --run
bash "$diag" p0 --source "$src" --name "$name-p0" --run
```

单项可将最后一条命令中的两处 `p0` 换为 `p1` 到 `p5`。
`cpu` 汇总 P4、P5。`gpu` 合并 P0–P3，共享模型和输入，消除重复条件。
`--smoke` 仅适用于 GPU 项，取第一批完整的 16 条标称 150 nt 的 read。
完整面板 192 条，每批 16 条。双模型各做一次原始回放及 40 种干预，
另有仅重算两头的平移对照。上轮通过配对筛选的 190 条用于干预，跳过原因保留。

单张 RTX 3090 预计完整回放 10–25 分钟，受存储和 GPU 负载影响。小样本约
1–4 分钟。每次 GPU 执行均会核验约 3.33 GiB 信号缓存和 687 MiB 模型文件。
CPU 表格汇总只读既有诊断表与收据，通常数秒至 1 分钟。建议外部工作目录
预留 1 GiB，显存预留 6 GiB。无需重新训练、读取 POD5 或训练 manifest。

## 结果解释

P0–P3 输出 `pN_summary.tsv` 和 `pN_reads.tsv`。两个模型分别为训练上限
150 nt 的 `original` 和排除了 150 nt 训练样本的 `holdout100`。
原生预测、状态和逐帧 Gate、Rate 均与上次归档校验。合成信号不赋予真实长度。
坐标沿用 raw sample 左闭右开定义。每帧对应 6 个样本，归档采样率 5 kHz。
所有干预保持原始 s_local，并按原有批次执行。回归值和共享状态分别保留。

- **P0 中断长度**。沿用上次插入点，插入 2、4、8、16、32、48、96 帧。
  同一条 read 取参考 head 背景中段，配对等长重复 Poly 候选片段。
  2 帧为 2.4 ms，无法推断其中包含几个碱基。看 `p0_paired.tsv`，
  记录背景减重复片段的配对差。负的 `right_delta` 表示插入点后 Gate
  更低。`far_right_delta` 排除切口相邻 30 帧。`paired_n` 给出配对数量。
- **P1 中断位置**。在最长匹配平台的可用内部区域约 25%、50%、75%
  的位置插入同一段 8 或 96 帧背景及等长对照。比较 `p1_paired.tsv`
  的左右 Gate 变化，结合 `p1_summary.tsv` 的判零及失败比例判断。
- **P2 长度响应**。重复同一个 48 帧候选片段，从增加 24 帧到 192 帧
  每次增加 24 帧，再延长至 240、288、336、384 帧。末段按需截取。
  `response` 为 Gate 总量增量除以新增帧数。`marginal_gate` 和
  `marginal_nt_per_frame` 分别报告相邻延长量之间每帧的 Gate 及长度增益。
  首段与原始信号比较。连续低增益区可提示饱和，不代表真实长度上限。
- **P3 平移和边界**。在信号之前或之后增加 96 帧真实背景或标准化零值，
  标准化零值对应模型的平均电流。右侧追加从下一完整帧开始，保留末帧原有补零。
  `shift_only` 将信号右移 96 帧后把编码特征对齐回原始窗口，再按原有效长度
  计算两个头。比较 `retained_gate_delta`、`retained_delta_nt` 和
  `delta_nt`。位置、卷积边缘效应和上下文可能同时参与变化。
- **P4 异常值分解**。在原 192 条面板中，按训练集速度中位数和标称长度
  构建参考时长。将时长和速度依次替换的两种顺序等权平均。
  `duration_effect_nt + speed_effect_nt` 等于平台样本数除以限幅后的
  s_local 再减标称长度。看 `p4_extremes.tsv` 中每个标称长度绝对偏差最大的
  10 条记录，并对照其他速度估计、平台覆盖度和边界风险。缺失平台留空。
- **P5 完整训练归档**。核验 19,548 步的三组初值、采样顺序、输入和验证 ID。
  `p5_summary.tsv` 分列原验证集 6,996 条及 192 条面板。original 学习全局
  和逐帧 Rate，fixed 固定 α=0.83、β=0，global 只学 α、β=0。
  上轮固定 Rate=1 仅训练了 512 步，不加入这次完整训练比较。先看
  `within_10_pct`、`paired_delta_abs_nt`、`zero_calls`、`failures`。
  失败计入容差分母，绝对差仅统计有效结果。`archived_sequence_edit_rate`
  来自旧序列验证子集，按模型记录，与长度分组无关。

标称长度是构建弱标签，平台与参考 head 边界均为暂定区间。
合成插入存在拼接效应，不能据此判定真实短中断的碱基数或逐 read 泛化准确率。
