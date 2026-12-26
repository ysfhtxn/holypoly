# V5-C 第一阶段 · 延长 Poly 信号后，前段贡献为什么会下降？

沿用完整的 `v5c_gate_closure` 归档。P0–P4 读取已有终点，在同一批 read 上做干预。
P5 重新训练并在训练过程中直接测量延长响应。两部分独立运行，均不评估测试集。
保留原数据集、训练入口、标签和 loss 定义。

## 运行

在仓库根目录执行。目标机器需要已配置的 `configs/local.yaml` 或环境变量
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`，以及已有的上游归档、
`v5b_length_limits` 信号缓存、`v5c_trajectory` 权重和原始 Bonito v5 模型。
P5 还需要配套的 V5-A 审计、长度和序列 manifest 及可解析的原始路径。
Git 同步仅传输代码。使用与上轮一致的运行环境和一张显式指定的 GPU。

下列命令在同一个 Bash 或 Zsh 窗口执行。第一段的 `probe` 一次跑完 P0–P4。
每段先预检，再运行小样本，成功后自动开始正式任务。

```bash
export GPU_ID=0
diag=diagnostics/v5c_prefix_suppression/run.sh
src=closure-20261226T124632Z
name="prefix-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" probe --source "$src" --name "$name-probe" --dry-run &&
bash "$diag" probe --source "$src" --name "$name-probe-smoke" --smoke --run &&
bash "$diag" probe --source "$src" --name "$name-probe" --run
```

第二段会启动 P5 训练，仍然传入上轮 `closure` 名称。旧轨迹只保存了第 2,048 步
的模型权重，中间时点仅有原始输入的预测记录，无法直接补算延长响应。

```bash
bash "$diag" p5 --source "$src" --name "$name-trace" --models c2 c5 --frozen-control --dry-run &&
bash "$diag" p5 --source "$src" --name "$name-trace-smoke" --models c2 c5 --frozen-control --smoke --run &&
bash "$diag" p5 --source "$src" --name "$name-trace" --models c2 c5 --frozen-control --run
```

- 只做预检时执行每段第一条命令，去掉末尾的 `&&`。预检只读归档结果表、配置和文件属性。
  只有 `--run` 会创建结果目录、读取信号缓存和权重、使用 GPU。
- 单项回放可将 `probe` 替换成 `p0` 到 `p4` 之一，换用独立的 `--name`。
  P0–P4 默认跑 C0、C2、C3、C5。P5 默认只跑 C2、C5，可指定 `--models c0 c2 c3 c5`。
  去掉三处 `--frozen-control` 可只训练原解冻策略，保留 P2 的终点替换实验。
- 输出位于 `<work_root>/<results_dir>/v5c_prefix_suppression/<name>/`。
  以 `complete.json` 为完成标志。失败时检查 `failure.json` 和终端日志。
  重跑请使用新名称，当前没有中途续训。逐 read 表与离线 HTML 含 read ID，仅保留在外部工作目录。

## 规模与成本

按当前归档和以往单张 RTX 3090 的实测速度估算，受硬盘与 GPU 负载影响。
两个小样本各使用一个 16 条的 150 nt 验证批次，P5 小样本每组仅训练 2 步。
小样本只用于验证执行链路。每次运行都需要校验相应缓存和权重。

| 正式任务 | 验证面板 | 单次预计读取量 | 预计时间 | 外部预留空间 |
|---|---|---|---|---|
| P0–P4 | 标称 80、100、150 nt 各 32、32、96 条 | 约 8–12 GiB | 15–40 分钟 | 1 GiB |
| P5 含冻结对照 | 标称 80、100、150 nt 各 16、16、32 条 | 约 12–20 GiB | 2–5 小时 | 3 GiB |

上表计入校验和重复读取。信号缓存约 3,405 MiB，P0–P4 模型文件约 1,674 MiB，
P5 配套输入约 489 MiB。两个小样本合计另预留约 5–15 分钟和 2 GiB 输出空间。
建议至少 16 GiB 主机内存，回放预留 10–12 GiB 显存，训练建议使用同规格 24 GiB 单卡。
每条正式训练轨迹使用 32,768 次长度抽样与 2,048 次序列抽样，抽样数包含重复 read。

## 结果判读

先看 `pN_summary.tsv`、`pN_by_length.tsv`，再用 `pN_reads.tsv` 查同一 read。
汇总以 read 等权，布尔均值为比例。构建标称长度仅作弱标签分层。原始信号坐标为
0-based 左闭右开区间。上采样后的单帧跨度为 6 个样本，插入点按 12 个样本对齐。
每个供体片段长 48 帧。延长时保持速度、原始前后缀信号、批次及输入宽度不变。
合成等效时长无法验证真实长 Poly 的准确率。

| 项目 | 重点 |
|---|---|
| P0 逐帧变化 | 打开 `p0_heatmap.html`，按起点、插入点或末端对齐。红色表示延长后减少，蓝色表示增加。只画原始帧。`p0_frames.tsv` 的 `gate_drop` 为原始值减延长值，图中悬停的 ΔGate 取反。 |
| P1 插入位置 | 同一供体增加 8 份，分别插在早、中、晚三个位置。比较固定前 24 帧的 `fixed_prefix_gate_drop` 和同一原中段的 `middle_delta_nt`。位置变化也影响上下文，不能据此单独判定绝对位置效应。 |
| P2 最后一层 | 保留两套已训练的 Poly head，校验编码器只有最后一层 Transformer 权重改变。比较原模型和换回预训练末层后的 `prefix_change_vs_trained`。训练全程冻结的对照见 P5。 |
| P3 TCN | 分别恢复插入点之前的投影输出和 block1–4 状态，或只替换各块残差增量。看 `recovered_prefix_nt` 和 `change_vs_unpatched_nt`。末块状态恢复用于校验，单独恢复有效不能确定抑制起源。 |
| P4 拼接影响 | `reinsert_one` 以删除一段原始窗口的信号为基线，比较放回原段、复制邻段及相位随机化。`extend_eight` 以未修改信号为基线，对比 8 次原样重复和 8 段独立随机化。两组基线不同，分别比较。随机化保留频谱幅度，无法代表独立测得的长平台。 |
| P5 训练轨迹 | 复用原始初始化、训练顺序和种子，分别在 0 至 2,048 步的 17 个时点测同一批 read。先看 `copies=8` 的 `marginal_response`。有冻结对照时看 `p5_paired.tsv` 的 `delta_marginal_response`，按同模型、同时间、同 read 计算冻结减微调后分标称长度平均，`higher_response` 为该差值大于零的比例。 |

`delta_nt` 由新增段贡献 `inserted_nt`、原前段变化 `prefix_delta_nt` 与原后段变化
`suffix_delta_nt` 相加得到。P0、P5 中 `copies=8` 的边际响应为从加 4 份到加 8 份
的预测增量除以这 4 份的等效时长，`copies=4` 对应从原输入到加 4 份。
响应接近零表示增加信号时长后预测长度几乎不变，结合三项贡献判断是否发生抵消。
0 nt 与 failure 独立记录。所有响应均为模型机制测量，不用于评选 checkpoint。

C2、C5 仅学习全局 α，分别以 150 和 100 nt 为训练上限。C0、C3 保留局部 Rate。
P5 的 `tuned` 解冻最后一层 Transformer，`frozen` 冻结整个编码器并训练 Poly heads，
此时原 CRF loss 只监测。新轨迹可能因数值差异偏离旧轨迹。
`native_abs_drift_nt` 与 `extended_abs_drift_nt` 分别比较归档的原始预测和终点延长预测。
对 `tuned` 可用于检查复现偏差，对 `frozen` 还包含训练策略变化。
