# V5-O 长度外推的 Gate 对照

用完整 V5-N 的回执定位 V5-D 的两个 2048 步模型。D4 训练上限为 150 nt，
D10 为 100 nt。固定同一批 validation read，检查两者在 150 nt 组的差异，
并在 D4 上测试放宽 Rate 修正幅度的效果。所有长度比较都使用构建标称弱标签。
只使用 validation，保留 0 nt 和 failure 的不同含义，不涉及独立 test。

## 执行全套

从仓库根目录执行。请在运行机设置 `HOLYPOLY_WORK_ROOT` 和
`HOLYPOLY_DATA_ROOT`，或填写 `configs/local.yaml`。保留已有的 Bonito 独立环境、
V5-N 及其上游归档、原始 D4/D10 权重、V5-A 配套 manifest 和质量表、
计时表、Bonito 模型、信号缓存及可访问的 POD5 路径。实际信号来自已校验的缓存。

```bash
export GPU_ID=0
diag=diagnostics/v5o_gate_transfer/run.sh
src=v5n-20261229T093830Z
name="v5o-$(date -u +%Y%m%dT%H%M%SZ)"
steps=512
echo "$name"

bash "$diag" all --source "$src" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --steps "$steps" --run
```

默认只预检。正式结果位于 `$HOLYPOLY_WORK_ROOT/results/v5o_gate_transfer/$name/`。
每次执行必须使用新名称。确认目录内存在 `complete.json` 后再解读全套结果。
中途失败保留 `failure.json` 和已完成的表。两步 smoke 只用于检查链路。

## 按需执行

沿用上面的变量。执行过 `all` 可跳过本节。P0、P1、P3 共享两次基线回放，
P2、P5 只使用归档表。若需分开执行，以下三条可以覆盖六项。

```bash
bash "$diag" cpu  --source "$src" --name "$name-cpu"  --run
bash "$diag" gate --source "$src" --name "$name-gate" --run
bash "$diag" p4   --source "$src" --name "$name-p4"   --steps "$steps" --run
```

也可单独选择一项。分别跑 P0、P1、P3 会重复读缓存和回放。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --steps "$steps" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

## 六项对照与读表顺序

| 阶段 | 观察内容 | 首读文件 |
|---|---|---|
| P0 | 同一 read 的十等分区间内 D10 相对 D4 的 Gate 均值差和高低转换比例 | `p0_summary.tsv` |
| P1 | 何时出现持续低 Gate，100 nt 附近是否比 80 和 120 nt 附近降得更多 | `p1_summary.tsv`、`p1_matched_windows.tsv` |
| P2 | 双向交换 Gate 积分，保留接收方的 α、速度分母、状态和判零 | `p2_overview.tsv` |
| P3 | 两模型上分别设置 Gate 下限或按比例打开，兼看 0 nt 组背景代价 | `p3_overview.tsv` |
| P4 | D4 固定 Gate，最近两窗 T1 Rate 的 β 取 0.10、0.125、0.15、0.20 | `p4_overview.tsv`、`p4_vs_b100.tsv` |
| P5 | 150 nt 组对照 V5-N 的 β=0.10 分支，评估速度、时长和候选边界风险 | `p5_summary.tsv`、`p5_by_deficit.tsv` |

- P0、P1 按原始 sample 顺序，坐标从 0 开始，左闭右开。P0 对每条 read
  的非空区间先求均值，再在组内按 read 平均。P1 先找 16 帧均值 ≥0.5 的窗口，
  再找与其不重叠的首个 16 帧均值 <0.5 的窗口。记录低窗口起点之前的累计
  预测长度，未出现事件的 read 保留，`near_100` 统计累计 90–110 nt 事件数。
  该事件仅描述 Gate 变化，不用于重定 Poly 边界或定义碱基中断。
- P1 的第二种比较用有效帧网格与 `stride / s_used` 构造时长等效 nt 轴，
  以帧中心划分每个观察点前后各 10 nt。变化量为后窗减前窗，
  `delta_change` 为 D10 变化量减 D4 变化量。`p1_window_summary.tsv` 要求当前
  观察点有完整支持，`p1_matched_windows.tsv` 对三个观察点使用同一批 read。
  该轴受速度估计影响，无法单独证明模型在 100 nt 设有硬阈值。
- P2 的两条基线 Rate 均为常数，按 `α × stride × sum(Gate) / s_used`
  即可重算。D4 训练时见过 150 nt，换入 D4 Gate 的 D10 只作机制对照。
  P3 取 k 为 0.05、0.10、0.20，对比 `max(g,k)` 与 `g+k*(1-g)`。
  `gates.npz` 按 `read_ids` 和 `offsets[i]:offsets[i+1]` 索引两个一维
  float32 数组 `d4`、`d10`，仅保存有效帧。
- P2 至 P4 分别报告连续回归 `raw` 和早期判零 `early_zero`。
  `hits10` 和 `net10` 记录与标称长度相差至多 10 nt 的条数和净变化。
  结合 `nt_0` 的 `over`、`lost10`、`nominal_bias` 检查背景误计。
  完整分层见各阶段的 `p*_summary.tsv`，逐 read 结果见 `p*_reads.tsv`。
- P4 每批共享冻结前向，四个分支分别从零初始化并使用独立 AdamW。
  保持 Huber、状态 CE 和参考 head CTC-CRF，系数 1、1、0.1，
  0 nt 长度权重 0.5。只有长度项向 Rate 分支传递梯度，D10 不训练。
  与 V5-N 步数相同时，先检查 `p4_control_replay.tsv` 的 β=0.10 重放差异。
  放宽 β 的收益应按本轮同预算的 β=0.10 分支判断。
- P5 复用历史 199 条 `short_at_both_speeds` 和其余 800 条作对照。
  检查固定 Gate 和完全打开时的 140 nt 可达性，另试原始速度、训练中位数和
  最近两窗速度作分母。额外样本数按帧网格向上取整，仅表示理论缺口。
  边界风险标记缺失单独计数，不能据此断言真实截断。快速版的 P5 仍查 V5-N 原归档。

## 预算

按上一轮单张 RTX 3090 24 GiB 耗时估算，建议主机内存至少 16 GiB。
每次 `all` 校验约 3,405 MiB 信号缓存、489 MiB 输入、687 MiB 历史权重和
59 MiB 计时表，含重复校验预计逻辑读取 10–15 GiB。
正式输出约 0.1–0.3 GiB 加运行缓存，建议给两次运行共预留至少 2 GiB。

| 方案 | 共享长度抽样 / 序列抽样 | 验证 read | 估计全套耗时 |
|---|---:|---:|---:|
| smoke | 32 / 2 | 112 | 1–4 分钟 |
| 128 步 | 2,048 / 128 | 6,996 | 10–18 分钟 |
| 512 步 | 8,192 / 512 | 6,996 | 15–25 分钟 |

只跑 `cpu` 约读 50 MiB 归档表，含校验约 100 MiB，输出约 15 MiB。
仅 `all` 或 `p4` 可以设置 `--steps`，仅含 GPU 的任务支持 `--smoke`。
