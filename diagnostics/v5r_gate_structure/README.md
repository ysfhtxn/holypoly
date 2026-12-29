# V5-R 帧级与 token 级 Gate 训练对照

用 V5-Q 正式归档定位 V5-P、O、N、D 及其训练来源，复用 V5-D 的初始化、
抽样顺序、速度修正和早期判零。每个分支从共同的初始权重独立训练，
不加载历史 D4、D10 训练终点。仅评估 validation，目标为构建标称长度弱标签。
本诊断不改变以往数据制作、模型训练或推理入口。

## 一次跑完 P0–P5

在仓库根目录运行。需要 Bonito 独立环境，以及原工作目录中的历史结果、信号缓存、
计时表、配套 manifest 和 Bonito 初始权重。通过环境变量
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT` 或 `configs/local.yaml` 配置两处根目录。

```bash
export GPU_ID=0
diag=diagnostics/v5r_gate_structure/run.sh
src=v5q-20261229T114102Z
name="v5r-$(date -u +%Y%m%dT%H%M%SZ)"
steps=512
echo "$name"

bash "$diag" all --source "$src" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --steps "$steps" --run
```

默认只读预检，不加载训练 manifest、权重、信号或 GPU。执行时只在外部工作目录
`results/v5r_gate_structure/<name>/` 新建结果，不允许覆盖或断点续跑。
`complete.json` 表示所选阶段全部完成，发生错误时查看 `failure.json`。

| 预算 | 每组长度抽样 | 每组序列抽样 | 每组验证 | 全部 8 组预计耗时 |
|---|---:|---:|---:|---:|
| `--smoke` | 32 | 2 | 112 | 2–6 分钟 |
| `--steps 128` | 2,048 | 128 | 6,996 | 45–65 分钟 |
| `--steps 512` | 8,192 | 512 | 6,996 | 85–115 分钟 |

按 V5-M 在单张 RTX 3090 24 GiB 上的历史计时估算，建议主机内存至少 16 GiB。
每次涉及约 3,405 MiB 信号缓存、489 MiB 训练输入、59 MiB 计时表。
计入反复初始化、校验和历史表，预计每次逻辑读取 12–20 GiB。
每组终点约 343 MiB，每次输出约 3–4 GiB 加缓存，两个运行合计建议预留 10 GiB。
smoke 只检查链路，128 步适合初筛。比较时保持步数一致。

## 对照定义

D4 的训练上限为 150 nt，D10 的训练上限为 100 nt。两个上限分别用于长度和
序列抽样、训练速度中位数、按文件留出的早期判零校准。D10 的 150 nt 只用于验证。
四种结构在两个上限各训练一次。运行 `all` 时共用缓存并复用所有已训练分支。

| 阶段 | 分析 | 单独执行的训练组数 |
|---|---|---:|
| P0 | 原始逐帧 Gate 的 D4 和 D10，同预算基线 | 2 |
| P1 | 同一 token 展开的两帧在 sigmoid 前平均有效 logit，与基线比较 | 4 |
| P2 | 最后 Transformer 输出直接计算 token Gate，与基线和 P1 比较 | 6 |
| P3 | token Gate 加 T1 最近两窗 Rate，与基线和 P2 比较 | 6 |
| P4 | 四种结构各自比较 100 nt 与 150 nt 训练上限 | 8 |
| P5 | 逐帧 Gate、0 nt 背景、历史困难组与同上限基线的回归检查 | 8 |

只需要一项时沿用上面的变量，任选一行。每行独立训练所需对照，跑完 `all` 后无需再跑。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --steps "$steps" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --steps "$steps" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --steps "$steps" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --steps "$steps" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --steps "$steps" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --steps "$steps" --run
```

## 模型和结果

- 沿用长度 Huber（δ=10 nt）、状态 CE、参考 head CTC-CRF，系数依次为
  1、1、0.1，0 nt 长度权重为 0.5。仅训练最后一个 Transformer 层和 Poly
  heads，CRF 冻结。沿用原始 sample 坐标和有效帧掩码，末对只有一帧时只计一帧。
- P2、P3 共用长度 head 的 TCN 参数，在上采样前再按 token 尺度计算一次，
  每个 Gate 值映射回同一 token 对应的两帧。状态读出保留在原帧尺度。
  token 尺度改变了 TCN 对应的时间跨度，并额外使用训练态 dropout。
  P3 沿用 V5-M 的 `local_nearest`，β=0.10，初始修正为零。
  分母仍取可靠性修正后截断的 `s_used`，最近两窗速度作为额外 Rate 输入。
- 先看 `overview.tsv` 和 `p0_summary.tsv` 至 `p5_summary.tsv` 中的
  `nt_150`、`prior_short`（正式版 199 条）、`positive` 和 `nt_0`。
  `hits10` 为与标称长度相差不超过 10 nt 的条数，`net10` 是相对 reference
  净增条数。失败单列且不计为命中。分别保留连续预测 `raw` 和早期判零
  `early_zero`。判读时同时检查 `zero_raw_gt10`、`zero_combined_gt10` 和失败数。
- P5 的 `p5_gates.npz` 以 read 顺序和 offsets 索引未填充的逐帧概率。
  `p5_reads.tsv` 记录相邻及隔帧翻转、帧对差、Gate 有效 sample 数和 Rate 修正。
  帧对差归零由结构保证。判断效果要看长度一致性和背景误计。
  `delta_gate_nt` 先固定基线 α 替换 Gate，再替换 α 得 `delta_alpha_nt`，
  最后计算 `delta_rate_nt`。三项之和等于同上限原始预测差，分解顺序会影响归因。
- 诊断 checkpoint 保存在每组的 `final.pt`。恢复时将 `head_config` 的
  `rate_beta` 先设为 0，构建相同联合模型。按 `joint_config["v5r"]` 的
  `gate_mode` 调用 `install_gate`，需要最近两窗时再用 `mode`、`rate_beta`、
  `sd_limit` 和 `fixed=False` 调用 `install_t1_rate`。严格加载权重后每批使用
  `GateBatches` 绑定特征和速度。
