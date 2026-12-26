# V5-C 奇数帧 Gate 关闭诊断

承接完整的 `v5c_gate_phase` 结果，定位 C5 奇数帧关闭的位置，检查它与候选电流平台、
边界和信号持续时间的关系。使用原有 2,048 步冻结终点，不训练、不改标签、不访问测试集。
C0、C2 训练上限为标称 150 nt，C3、C5 为 100 nt。C0、C3 保留局部 Rate，
C2、C5 只学习全局 α。

## 运行

在仓库根目录使用已配置的 `configs/local.yaml` 或环境变量
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。另一台机器需要已有的完整相位诊断、
`v5b_length_mechanism` 暂定平台表、`v5b_length_limits` 信号缓存和
`v5c_trajectory` 的四组可信权重。脚本按上游完成记录及哈希查找本机归档。
只通过 Git 同步代码不会传输外部归档。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_closure/run.sh
src=phase-20261226T120124Z
name="closure-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

`--dry-run` 检查小表、校验记录、文件属性、批次和时长干预支持数量。实际运行时
才读取并校验信号缓存和所需权重。每次使用新名字，完成标志为
`<work_root>/<results_dir>/v5c_gate_closure/<name>/complete.json`。
异常保留 `failure.json`。运行目录中的逐 read 数据只保存在外部工作目录。

- `all` 让 P1 与 P3 复用信号。单张 RTX 3090 估计小样本约 1–4 分钟，
  正式约 4–10 分钟。两次运行各涉及 3,405 MiB 信号缓存和 1,373 MiB 权重。
  计入校验和重复读取，合计预计读取约 12–20 GiB，外部预留 1 GiB、空闲显存约 10 GiB。
- `--smoke` 在 P0–P3 只取原验证批次中 0、150 nt 各 16 条。正式面板为 288 条。
  P4、P5 始终复用全部 6,996 条归档验证记录。
- 单独执行可以将 `all` 换成 `p0` 到 `p5`。只有 P3 使用 GPU。
  也可以按下面两行分开执行，两次都需要读取缓存。分开执行和上面的整套命令选一种即可。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --run
bash "$diag" p3  --source "$src" --name "$name-p3"  --run
```

## 如何解读

每项输出 `pN_reads.tsv` 和 `pN_summary.tsv`。汇总以 read 等权，布尔均值为 0–1 比例，
没有可比证据的测量写 NA。使用构建标称长度作为弱标签。所有容差与偏差均相对于该标称值。
0 nt 与 failure 分开，失败不计入回归均值，容差命中记为否。

| 阶段 | 读表要点 |
|---|---|
| P0 | C5 从候选帧 0 起计，只在奇数帧序列上寻找 Gate < 0.5 的连续段。`p0_events.tsv` 分开左端、右端、内部及全闭，样本坐标为包围这些帧的原始区间 [start,end)，包含中间跳过的偶数帧。缺失贡献按每个奇数帧的 (1−Gate) × α × 6 / clip(s_local,4,60) 累加。 |
| P1 | 用归档标准化参数将缓存还原为 pA。见 `p1_odd_frames.tsv` 的电流、实际覆盖比例和缺失贡献。按原始样本计算每帧与暂定平台的重叠，部分尾帧按实际宽度分摊积分。没有平台的 read 保留为无证据，不能直接当作背景。 |
| P2 | 记录 Gate 和平台的原始边界。将两者投影到相同的奇数帧网格，以首尾有重叠的奇数帧为平台参照。`left_inside_ms`、`right_inside_ms` 为正表示 Gate 从该侧向内收缩。结合 `p2_by_risk.tsv` 和 `p2_support.tsv` 检查不确定边界及不可比样本。 |
| P3 | 在最长暂定平台内部选择同一段 48 帧信号，额外重复 1、2、4、8 次，固定原始前后缀、速度、输入宽度和相位。比较原片段的 `retained_delta_nt` 与新增片段的 `inserted_nt`，两者之和需复原 `delta_nt`。`marginal_response` 为相邻档预测增量除以新增等效时长，首档相对原输入。检查 `p3_by_length.tsv` 与 `p3_support.tsv`。 |
| P4 | 以 C5 奇数帧全开、偶数帧全关公式为参照。看 `gain_nt`、`rescued10`、`lost10`，再查 `p4_by_frames.tsv`。整套或 CPU 模式还会输出 `p4_panel.tsv`、`p4_by_effect.tsv`，将改善或恶化与 P0–P2 的实测区域相连。 |
| P5 | 在四模型相同 read 上比较三种不分相位的时长基线。`raw` 直接用候选样本数除以截断后的 s_local，`shared_c2_alpha` 再乘相同的 C2 α，`own_scale` 乘各模型自身 α，C5 取 α/2。基线无验证集拟合。状态沿用原模型，联合命中只比较替换长度计算后的变化。 |

`gain_nt` 为基线绝对偏差减去模型绝对偏差，正值表示更接近标称长度。
`half_match` 是 Gate 总和与 floor(T/2) 相差不超过 0.001。该条件只能表明总量相近。
P3 的重复操作会引入拼接及上下文变化，不能把新增等效时长当作真实 Poly 长度。
当前归档四档共同支持 197 条，其中 150 nt 为 96 条。0、20 nt 均无合适内部片段，
不参与 P3 效应均值。平台和候选边界没有逐 read 真值保证。
