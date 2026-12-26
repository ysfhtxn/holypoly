# V5-C 两阶段实验

先用已有验证表分解长度，再从 Bonito v5 原始参数出发，比较训练上限与局部 Rate
的关系。两阶段都用上轮完整的 `v5b_gate_cap` 归档。两阶段可独立重跑，保留之前的
数据制作、训练和诊断入口。

## 在运行机准备

从仓库根目录运行。使用已有 `src/bonito/.venv`。在 `configs/local.yaml` 配置
`paths.work_root`、`paths.data_root`，也可导出 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT` 覆盖配置。如果原始 POD5 挂载路径变化，同时导出
`HOLYPOLY_POD5_ROOT`。Git 只同步代码，运行机需要能访问对应的外部归档。

- P 阶段读取 cap 及上游历史目录的完成记录、验证表、帧表和组件交换结果。
- C 阶段还要能访问 `v5b_block1` 的 512 步缓存、C 组训练摘要、V5-A 审计、
  配套的长度和序列 manifest、Bonito 初始模型及归档记载的路径。
  训练校验原 POD5 路径，信号从历史缓存获取。缓存不匹配时停止。
- 仅使用可信归档。默认只读预检，加 `--run` 后才会在
  `<work_root>/<results_dir>/v5c_mechanism/<name>/` 创建新目录。
  每次执行换新名字。成功看 `complete.json`，运行错误看终端及 `failure.json`。

## 阶段一 · P0–P5

```bash
diag=diagnostics/v5c_mechanism/run.sh
src=cap-20261225T194301Z
name="v5c-p-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" diagnose --source "$src" --name "$name" --dry-run &&
bash "$diag" diagnose --source "$src" --name "$name" --run
```

CPU 处理约数十 MiB 的归档表，通常数秒至一分钟，建议预留 200 MiB 磁盘。
预检在内存中核对计算，不打开信号、模型或训练 manifest。单项执行将
`diagnose` 换为 `p0` 至 `p5`。各项输出 `pN_reads.tsv` 和 `pN_summary.tsv`。

| 编号 | 重点 |
| --- | --- |
| P0 | 对齐 192 条验证 read 的有效帧。交换 Gate 和 Rate，交互平分。两项贡献相加等于 holdout100 减 original 的预测变化。另看 `p0_thirds.tsv` 和 `p0_frames.tsv`。 |
| P1 | 固定 Gate 和速度分母，在两模型上比较原 Rate、仅 α、常数 1、去掉 α、相对 α 限幅 ±5% 和 ±10%。推理时限幅与重新训练 β=0.10 的含义不同。 |
| P2 | 背景位置及内容干预。分别以原信号和同位置零背景作对照，分解 Gate 时长与 Gate 加权平均 Rate 的贡献。右侧信号来自移放的左前缀。 |
| P3 | 查看相邻合成延长档位的 `marginal_response`。第一档从各自原始时长开始。优先看 `cohort=common`，并用 `p3_support.tsv` 核对缺失原因。 |
| P4 | 根据八种组件组合，按六种替换顺序平均分配 encoder、TCN 和 Gate 输出投影对有效时长的贡献，单位 ms。 |
| P5 | 统计全部 6,996 条验证 read 的平台、两侧边界、中断、move 异常和缺失情况。查 `p5_combinations.tsv`，保留标称 0 nt 与平台冲突记录。 |

P0 的有效帧按原始 sample 坐标左闭右开，末帧按模型积分约定处理。
P2、P3 只有聚合量，平均 Rate 会随 Gate 权重变化。合成延长的等效 nt
用于比较响应，不提供真实超长样本标签。

## 阶段二 · C0–C5

| 训练标称上限 | β=0.25 原 Rate | β=0.10 | β=0 仅学习全局 α |
| --- | --- | --- | --- |
| 150 nt | C0 | C1 | C2 |
| 100 nt | C3 | C4 | C5 |

```bash
export GPU_ID=0
diag=diagnostics/v5c_mechanism/run.sh
name="v5c-c-$(date -u +%Y%m%dT%H%M%SZ)"
args=(--source cap-20261225T194301Z --trace trace-20261225T072031Z)
echo "$name"
bash "$diag" train "${args[@]}" --name "$name" --steps 512 --dry-run &&
bash "$diag" train "${args[@]}" --name "$name-smoke" --smoke-steps 2 --run &&
bash "$diag" train "${args[@]}" --name "$name" --steps 512 --run
```

- `GPU_ID` 选择一张物理卡。六组串行，复用一次缓存加载。将 `train` 换为
  `c0` 至 `c5` 可以只跑一组。配对与交互表由整套 `train` 生成。
- 两步检查和正式短训练每次都校验缓存的 14,902 条信号约 800 MiB 和
  约 489 MiB 输入。计入文件校验和多次模型初始化，每次逻辑读取量约 5 GiB。
  建议预留 1 GiB 外部空间、8 GiB 可用显存、8 GiB 主机内存。参考此前
  RTX 3090 的 512 步跟踪，两步检查估计 2–6 分钟，六组各 512 步约
  75–100 分钟。预算紧张可把两处 `--steps 512` 改成 `--steps 256`
  或 `--steps 128`。短流程只检验链路。
- 训练从同一初始权重、种子和已有 C 组采样顺序开始，学习全局 α。
  C3–C5 两条训练流都排除 150 nt，验证保留该组。联合 loss 为长度
  Huber（δ=10 nt）、共享状态 CE、参考 head CTC-CRF，权重 1、1、0.1。
  仅最后一层 Transformer 与 Poly heads 参与训练，CRF 参数冻结。
- 在预算内的 128、256、512 步验证。保留逐 read 表、损失、采样摘要和环境，
  不保存模型权重，不支持中断续训。读 `comparison.tsv` 时先筛选
  `stratum=nominal_length_nt` 和 `group=150`。验证面板中 60、80、100 nt
  各 32 条，150 nt 共 96 条。没有标称零样本，不能据此评估零样本识别能力。
- `paired_summary.tsv` 统一用 model 减 reference。看 C3−C0、C4−C1、C5−C2
  的 `delta_ms`、`delta_nt`、`delta_abs_nt`、`delta_within10_pp` 和状态变化。
  `interaction_summary.tsv` 比较 (C4−C1)−(C3−C0) 与 (C5−C2)−(C3−C0)。
  若原上限差为负，正交互表示差值上移。需同时检查两侧原值，以排除因
  150 nt 训练组自身退化而缩小差距的情况。
- 标称长度均为构建级弱标签。容差命中率以全部 read 为分母，failure 计未命中。
  绝对差只统计非失败记录，判零另计。这里只比较早期学习，未使用测试集，
  无法据此确认收敛结果、独立逐 read 准确率或真实 >150 nt 外推能力。
