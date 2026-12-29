# V5-M 冻结 T1 的有界 Rate 对照

从仓库根目录运行。单卡串行，默认只预检。历史训练入口和数据集保持不变。
使用原 Bonito v5 权重，按 V5-D 采样轨迹从头重训同预算 D4 和 D10。
验证指标只表示与标称构建长度的一致性，不代表单条 read 的真实长度准确率。

## 运行

在运行机器的 `configs/local.yaml` 中填写实际路径，或导出
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`，环境变量优先。
保留 `src/bonito/.venv`、完整 V5-L 上游归档、V5-A 质量表、原计时窗口审计表、
长度与序列 manifest、Bonito 模型和 `v5b_length_limits` 的信号缓存。
POD5 路径仍需可访问，信号使用已校验缓存。Git 只同步代码。

```bash
export GPU_ID=0
diag=diagnostics/v5m_t1_rate/run.sh
src=v5l-20261229T072415Z
name="v5m-$(date -u +%Y%m%dT%H%M%SZ)"
steps=512
echo "$name"

bash "$diag" all --source "$src" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --steps "$steps" --run
```

预检只读取已有结果、早期特征、配置和文件属性。训练只写入外部结果目录
`results/v5m_t1_rate/<name>/`，已存在的目录会拒绝写入。每次重跑请换新名字。
每次 `all` 共享基线和信号缓存。可把 `all` 换成 `p0` 至 `p5` 中的一项，
会自动训练该项所需的配对组。单独运行时仅提供本次可算的对照。无中断续训。

| 每组预算 | 8 组预计总耗时 | 每组长度抽样 | 每组序列抽样 | 每组验证 |
|---|---:|---:|---:|---:|
| `--smoke` | 5–15 分钟 | 32 | 2 | 112 |
| `--steps 128` | 50–90 分钟 | 2,048 | 128 | 6,996 |
| `--steps 512` | 1.5–2.5 小时 | 8,192 | 512 | 6,996 |

依据历史 D4 和 D10 分段计时估算。单张 RTX 3090 24 GiB，建议主机内存至少
16 GiB。每次运行核对约 3,405 MiB 信号缓存、489 MiB 训练输入和 59 MiB 计时表。
含摘要校验、重复初始化和结果读取，估计每次逻辑读取约 12–20 GiB。
每组终点约 343 MiB，每次约 3 GiB 加运行缓存，smoke 和正式版合计建议预留
10 GiB。smoke 仅检验链路，128 步仅用于筛选，不直接与历史 2,048 步终点比较。

## 对照与约束

| 阶段 | 训练或对照 | 主要问题 |
|---|---|---|
| P0 | d4、d4_bias | 按文件留出的全局偏移能解释多少残差 |
| P1 | global 对 d4 | 每条 read 使用一个 T1 修正因子是否有效 |
| P2 | local 对 d4，全套另对 global | T1 局部变化是否额外有用 |
| P3 | nearest 对 local 和 d4 | 最近两个合格计时窗是否额外有用 |
| P4 | fixed_gate 对 d4 | 固定同一 Gate 和 α 后单独学习 Rate 能改善多少 |
| P5 | d10、d10_bias、local100、nearest100 | 最高训练到 100 nt 后，150 nt 外推是否退化 |

所有组沿用长度 Huber（δ=10 nt）、状态 CE 和参考 head CTC-CRF，权重
1、1、0.1，0 nt 长度权重 0.5。只解冻末层 Transformer 和 Poly heads，
原 CRF 冻结。P4 使用同次运行 D4 的训练终点，重置优化器，再用相同抽样训练
一个预算。整个旧网络固定在 eval，只有新增 Rate 权重有梯度，状态和 CRF
作为监测项。逐帧 Gate 最大差须 ≤ 1e-6，α、分母和状态须一致。
P4 是额外训练的机制检查，不参与等预算排名。

长度仍按 `6 × α / s_used × Σ Gate_t (1 + β tanh(z_t))` 积分。
分母沿用 D4/D10 的可靠性修正和截断，训练速度中位数在各组上限内独立估计。
基线 β=0，新增分支默认 β=0.10，可显式传 `--beta 0.25`，两次运行用相同设置。
投影权重初始化为零，T1 特征按 token 做无参数 LayerNorm。
P1 对有效 token 的线性得分取均值，P2–P5 的局部模型将每个 T1 得分映射到
两个相邻积分帧。padding 不计入均值或积分。nearest 另加入一个可学习系数乘
`log(s_used / s_nearest2) / 0.15`，尺度取原计时规则。按窗口序号保留
`status=ok` 且结束不晚于候选起点的最后两窗，取 samples/nt 中位数。
不足两窗时沿用原 s_local，记录回退。验证正长度的该输入与 V5-L 逐条核对。

P0/P5 的 bias 在验证集按 POD5 文件留出，仅用其他文件中未失败、上限内的
正长度记录拟合一个平均残差，长度下限为 0。判零沿用 V5-D 的按文件留出
早期读出，保留 failure。P5 的长度、序列训练流和两类校准均排除 150 nt。
不评估 test，同一采集文件内可包含不同 split 的不同 read，不作独立批次推断。

## 查看结果

- 先看 `overview.tsv` 的 `positive`、`nt_150` 和 `nt_0`。
  `hits10` 为 ±10 nt 内条数，`net10` 为相对 reference 净增条数。
  `gain_pp` 为百分点差，`nominal_mae` 仅在非失败 read 上计算。
  `comparison.tsv` 含原始回归和组合判零两种输出及文件、长度、质量等分层。
- `p0_reads.tsv` 至 `p5_reads.tsv` 及同名前缀的 `*_summary.tsv` 保存逐条结果
  和配对比较。`rate_correction_nt` 使用当前模型自己的 Gate 和 α 计算，
  `rate_span` 是有效帧最大与最小 Rate 之差。`timing.tsv` 记录两窗输入。
- 每组目录含 `step_*.json`、`final.pt`、`reads.tsv` 和回执。新分支 checkpoint
  仅供本诊断使用。恢复时先按 `head_config` 将 β 设为零构建相同联合模型，
  用 `joint_config["v5m"]` 中的 mode、rate_beta、sd_limit、fixed_gate 调用
  `install_t1_rate`，再严格加载权重。每批前向使用 `rate_batch` 绑定特征。
- 根目录的 `complete.json` 表示所选阶段全部完成。若出现 `failure.json`，
  按其中的错误排查，保留原结果目录。

