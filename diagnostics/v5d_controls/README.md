# V5-D · 速度修正与零长度权重训练对照

本目录独立于历史训练入口。使用 V5-C 轨迹同一套 Bonito v5 初始权重、随机种子、
C 组采样与冻结配置。每组单独初始化模型和优化器，单张 GPU 串行。
不加载训练后的权重，不评估 test，不使用基于持续时间的 α 校准。长度均为构建标称弱标签。

## 运行

从仓库根目录运行。运行机需要已有的 `src/bonito/.venv`、本机
`configs/local.yaml` 或 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。
如原始 POD5 挂载点变化，设置 `HOLYPOLY_POD5_ROOT`。Git 仅同步代码。
保留上游结果树、V5-A 质量表、长度与参考 head 序列 manifest、原始 Bonito 权重及
`v5b_length_limits` 缓存。训练会核对 POD5 路径，信号从经过校验的缓存读取。

```bash
export GPU_ID=0
diag=diagnostics/v5d_controls/run.sh
src=generalization-20261227T103056Z
traj=trajectory-20261226T071506Z-train
name="v5d-$(date -u +%Y%m%dT%H%M%SZ)"
steps=2048
echo "$name"

bash "$diag" all --source "$src" --trajectory "$traj" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --trajectory "$traj" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --trajectory "$traj" --name "$name" --steps "$steps" --run
```

每次写入都要用新名字。预检不写文件，读取结果表、早期特征、配置与文件属性。
两步检查覆盖全部 12 组，验证子集保留原批次，共 112 条，只用于检查链路。
正式版每组验证 6,996 条。仅需短训筛选时把 `steps` 改为 512 或 128。
短训不复现 2,048 步终点，不能和原终点的指标直接比较。

| 预算 | 单次 all 预计时间 | 每组长度抽样 | 每组序列抽样 |
|---|---|---:|---:|
| smoke | 约 5–20 分钟 | 32 | 2 |
| 512 | 约 2–4 小时 | 8,192 | 512 |
| 2048 | 约 7–10 小时 | 32,768 | 2,048 |

按已有 RTX 3090 的四组 2,048 步轨迹估算。建议单卡 24 GiB、主机内存
16 GiB 以上。每次训练核对约 3,405 MiB 信号缓存、489 MiB 输入，计入哈希、
重复初始化与结果表预计逻辑读取 12–20 GiB。每个终点含优化器约 344 MiB。
小样本和正式版合计建议预留 12 GiB 外部空间。无中断续训，已完成组的独立
回执和终点可单独查看。

仅做原 199 条时长受限记录审计，使用同一窗口上面设置的变量即可。CPU 读取约
6 MiB 已有结果表，校验在内约 12 MiB 逻辑读取，预留 20 MiB 输出空间。

```bash
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

`all` 已包含 P5。也可把 `all` 改成 `train` 单独执行 P0–P4，或改为 `p0`
到 `p4` 之一单独执行该行对应组。单独运行仅比较同一次运行中存在的组合。

## 配对设计

| 阶段 | 组 | 训练上限 | 速度分母 | 0 nt 长度权重 |
|---|---|---:|---|---|
| P0 | D0 | 150 | 原始 | 1 |
| P1 | D1 | 150 | 可靠性修正 | 1 |
| P2 | D2、D3 | 150 | 原始 | 0.5、0.25 |
| P3 | D4、D5 | 150 | 可靠性修正 | 0.5、0.25 |
| P4 | D6–D11 | 100 | 依次重复 D0–D5 | 同对应组 |
| P5 | CPU 审计 | — | 第十阶段固定分组 | — |

- 模型使用 β=0、可学习全局 α、无退出偏置，解冻最后一层 Transformer 与 Poly heads，
  保留原 CRF。长度 Huber（δ=10 nt）、状态 CE、参考 head CTC-CRF 的系数仍为
  1、1、0.1。仅改变已有的 `zero_nt_length_weight`，不变更状态权重或监督目标。
- 速度修正使用 V5-A 选中计时窗的对数标准差 σ 和训练侧中位数 M。
  令 `w=1/(1+(σ/0.15)^2)`，在内存中将长度训练和验证记录的分母换成
  `M^(1-w) × s_local^w`，再按模型原配置截断。保留所有重复抽样，原文件不变。
  M 按各上限内不重复的训练记录计算。长度和序列两条训练流都排除上限外样本。
- 判零使用冻结的第一层 Transformer 已保存向量，在 validation 内逐 POD5 文件
  留出。100 nt 组的判零校准同时排除 150 nt，验证仍保留 150 nt。
  第八阶段早期特征由第十阶段单独复核，本入口核对该摘要并复算原判定。
  基础模型可能见过同文件的其他训练 read，不能据此声称独立批次泛化。
- P5 固定使用第十阶段 C2 的 `short_at_both_speeds`，与其余 800 条标称
  150 nt 记录比较两侧余量、平台间隙、中断、边界未知和全开时所需 α 与计时。
  `right_has_room` 只检查坐标余量。上限不足不能证明物理截断或实际真实长度。
  这些分组只用于验证分析，不参与抽样、速度修正或训练。

## 查看结果

结果位于 `<work_root>/<results_dir>/v5d_controls/<name>/`。
检查 `complete.json`，失败时查看 `failure.json`。模型和优化器在各组的
`final.pt`，实际实验组与修正参数保存在 checkpoint 的 `joint_config.v5d`。
本目录是诊断入口，复用终点时需按该配置处理速度。早期判零另见 `early_calls.tsv`。

- `baseline_drift.tsv` 对照相同步数的旧 C2、C5，短训只比较旧面板。
  2,048 步版另核对第十阶段采用的 C2 原回归。训练可能因硬件和数值差异分叉。
- `comparison.tsv` 与 `pN_summary.tsv` 中，先看 `raw/positive`、
  `raw/nt_150`、`early_zero/all` 和 `raw/prior_short`。
  raw 保留原回归和共享状态，early_zero 使用独立判零覆盖为 0。两者均保留
  failure，偏差统计排除失败，容差比例将失败计作未命中。另按质量、速度和文件分层。
- `paired_summary.tsv` 中 `gain_pp` 和 `ae_gain_nt` 为正表示 model 优于 reference。
  `timing` 比较训练及推理都修正，`inference_only` 仅换推理分母，
  `training_only` 进一步隔离训练阶段修正的增益。`zero_weight` 比较零样本权重，
  `cap` 比较 100 与 150 nt 训练上限。优先比较相同预算、相同输出模式。
- `p5_focus.tsv` 保留历史 199 条，`p5_reads.tsv` 保留 999 条。
  新模型对这 199 条的表现见训练组的 `prior_short`。该子集由旧模型误差选出，
  需要同时检查全部 150 nt 记录，避免仅按困难子集选择模型。
