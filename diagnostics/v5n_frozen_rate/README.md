# V5-N 冻结 2048 步 D4 和 D10 的 Rate 对照

入口独立于历史训练。使用正式 V5-M 的回执定位 V5-D 的 2048 步权重。
V5-M 只提供来源和校验信息。每个批次只计算一次冻结的主模型，
在内存中将同一组 T1 特征、有效帧掩码、Gate 和 α 提供给各 Rate 分支。
每个分支从零独立初始化并使用独立 AdamW 状态，训练和验证都不落盘保存 T1。

## 运行命令

从仓库根目录执行，运行机需要现有的 `src/bonito/.venv`。用
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT` 指定路径，或配置
`configs/local.yaml`。机器上应保留 V5-M 及上游归档、历史 D4/D10 权重、
V5-A 质量表、计时审计、配套长度与序列 manifest、Bonito 模型和
`v5b_length_limits` 信号缓存。POD5 路径需可访问，信号来自已校验的缓存。

```bash
export GPU_ID=0
diag=diagnostics/v5n_frozen_rate/run.sh
src=v5m-20261229T075052Z
name="v5n-$(date -u +%Y%m%dT%H%M%SZ)"
steps=512
echo "$name"

bash "$diag" all --source "$src" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --steps "$steps" --run
```

默认只预检。每次写入需要新名称。输出位于外部工作目录的
`results/v5n_frozen_rate/<name>/`。可以单独执行某一阶段，以下六条供选用。
执行过 `all` 后无需重复运行。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --steps "$steps" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --steps "$steps" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --steps "$steps" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --steps "$steps" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --steps "$steps" --run
```

| 阶段 | 冻结基线 | Rate 对照 |
|---|---|---|
| P0 | D4 | β=0，单独执行时用 CPU 读取完整归档 |
| P1 | D4 | 每条 read 一个 global 因子，β=0.10 |
| P2 | D4 | local，每个 T1 token 对应两个积分帧，β=0.10 |
| P3 | D4 | local 与加入最近两窗速度的 nearest，β=0.10 |
| P4 | D4 | 三种模式分别训练 β=0.025、0.05、0.10 |
| P5 | D10 | 同一套九组，训练上限 100 nt，验证保留 150 nt |

全套共享重复对照，共 18 个 Rate 分支。各用原长度 Huber、状态 CE 和参考
head CTC-CRF，系数 1、1、0.1，0 nt 长度权重 0.5。固定主模型为 eval，
只有长度项给新增 Rate 参数提供梯度。保持 D4/D10 的速度分母、早期判零、
split 和训练抽样前缀。P5 校验历史及当前两条训练流的上限和判零校准上限。
只评估 validation。结果衡量与构建标称长度的吻合程度，无逐 read 真值。

## 预算与结果

基于 V5-M 固定 Gate 组的分段计时估算。建议一张 RTX 3090 24 GiB、主机内存
至少 16 GiB。每次 all 检查 3,405 MiB 信号缓存、约 489 MiB 训练输入、
687 MiB 历史权重和 59 MiB 计时表。含重复校验预计逻辑读取约 10–15 GiB。
每次完整输出约 0.1–0.3 GiB 加运行缓存，建议给小样本和正式版共预留 2 GiB。

| 每分支步数 | 每个基线的长度及序列抽样 | 验证数 | 全套估计耗时 |
|---|---|---:|---:|
| smoke 两步 | 32 和 2 | 112 | 1–4 分钟 |
| 128 | 2,048 和 128 | 6,996 | 12–22 分钟 |
| 512 | 8,192 和 512 | 6,996 | 20–35 分钟 |

- `overview.tsv` 对照同一基线，按模型和分组去重。先看正长度、150 nt、0 nt
  和历史时长受限组。重点查看 ±10 nt 的 `net10`、`nominal_mae` 和失败数。
- `transitions.tsv` 分开统计从低估或高估回到容差内的条数、原命中转为低估
  或高估的条数，以及仅改变 Rate 时理论上仍然无法命中的数量。
- `comparison.tsv`、`p*_summary.tsv` 和 `p*_reads.tsv` 保留分层配对结果和逐条输出。
  `b025`、`b050`、`b100` 分别对应 β=0.025、0.05、0.10。
- `d4_replay.json` 和 `d10_replay.json` 记录本次冻结基线与历史结果的偏差。
  `all` 使用本次回放作为共同基线，逐条检查历史数值、容差分组和状态。
- 每个 `rate.pt` 只保存新增权重、优化器、采样和来源信息，须配合其中
  `endpoint.sha256` 指定的原权重使用。按 `spec` 和 `scale` 调用
  `install_t1_rate(..., fixed=True)`，再把 `model_state_dict` 严格加载到
  `length_head.rate_proj`。nearest 的 `rate_batch` 另需传入
  `log(s_used / s_nearest2)`。运行完成以根目录 `complete.json` 为准。

