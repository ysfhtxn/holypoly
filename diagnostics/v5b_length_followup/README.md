# V5-B 长度复核 P0、P1、P2

从已完成的 `v5b_length_mechanism` 完整结果复核 `lr3e-4_e6_2048`。
保持 checkpoint、状态头、训练和划分不变。只分析正向 poly(A) 验证集。
构建标称长度是弱标签。未使用独立 test，也不生成新的训练标签。

## 在仓库根目录运行

使用之前机器上的 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`，单卡实验还需要
`HOLYPOLY_POD5_ROOT`。如果使用已填好的本机配置，可将配置参数换为
`--config configs/local.yaml`。环境变量优先。只加载可信归档。

```bash
export GPU_ID=1
diag=diagnostics/v5b_length_followup/run.sh
source_run=mechanism-20261222T133805Z-full
name="followup-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" all --config configs/default.yaml --source "$source_run" --name "$name" --probe --dry-run &&
bash "$diag" all --config configs/default.yaml --source "$source_run" --name "$name" --probe --run
```

预检验证输入哈希、read 顺序和长度积分，列出干预样本数和文件大小。
加 `--probe` 时还检查原模型、快照、长度 manifest 和 POD5 根路径是否存在。
预检不读取模型权重、原始信号或 manifest 内容，不写结果。

默认不加 `--probe` 时只进行 CPU 统计。分开运行可用以下命令，使用不同输出名。
P1、P2 一起运行能复用一次模型加载、读盘和原始前向。

```bash
bash "$diag" p0 --config configs/default.yaml --source "$source_run" --name "$name-p0" --run
bash "$diag" p1 --config configs/default.yaml --source "$source_run" --name "$name-p1" --probe --run
bash "$diag" p2 --config configs/default.yaml --source "$source_run" --name "$name-p2" --probe --run
```

CPU 阶段通过 Bonito 独立环境读取约 38 MiB 的历史诊断文件，其中包含 6,996 条
逐 read 输出和对应有效帧。需数十秒，写出约 8 MiB 的表格。
单卡干预默认 `--per-group 32`，原归档选出 192 条，额外需要约 644 MiB
模型、约 12 MiB 解压后信号和原长度 manifest 的哈希与筛选扫描。实际 POD5
I/O 受分块和缓存影响。单张 RTX 3090 估计 3–10 分钟，含初始化和文件访问。
建议预留 1 GiB 外部空间含临时缓存。首次小样本检查可在两条命令中同时
增加 `--per-group 2` 并使用新名字，此参数只影响 GPU 干预。

结果写入外部 `results/v5b_length_followup/<name>/`，禁止同名覆盖。
只解读存在 `complete.json` 的运行。失败时查看 `failure.json` 后换新名称。
若跨机器迁移，保留 work root 下的相对布局。图册、验证输出和摘要都要同步，
以便核验原归档。`REPORT.md` 汇总所选阶段，`plan.json` 记录来源与命令。

## 观察量

- P0 在 `p0/comparison.tsv` 比较原始回归、0.7 判零、可靠性收缩和组合方案。
  沿用归档训练中位数和离散度阈值，权重为
  `1 / (1 + (speed_log_sd / limit)^2)`，在 log 域对原计时和训练中位数加权。
  不用标称长度挑选方案。共享状态为 zero_nt 且概率至少 0.7 才置零。
  failure 保留并计为未命中。`paired.tsv` 给出按长度和文件分层的配对
  bootstrap 95% 百分位区间，默认 `--draws 1000 --seed 20260923`。
  `delta_pp` 为 ±10 nt 命中率变化的百分点，`delta_abs_nt` 为绝对差的变化。
  区间仅覆盖当前文件内的抽样波动。
- P1 在 `p1/phase.tsv` 对两端各排除 20、30 帧后的活跃相邻帧计数，
  索引从候选起点的第 0 帧开始，不跨未激活帧配对。统计 Rate 相对 α 的
  高低切换率及两端的净修正。另比较去掉局部修正、固定加 4 nt、
  只保留两端或只保留中段。后两项各用 30 帧边界，短 read 不重复计数。
- P2 在 `p2/bins.tsv` 分别统计原始帧数、软 Gate 总和与前、中、后关闭量。
  未达到 Gate 阈值的整条 read 单独计数。`slopes.tsv` 在 200–600 帧内
  围绕 300、350、400 帧分别拟合两侧斜率。优先看 150 nt 组及其文件、
  速度分层，避免不同长度构建混合带来的误判。观察斜率无法验证远端泛化。

## 单卡干预

依据原始帧数分层，固定随机种子，在 80、100 nt 和 150 nt 的四个帧数组中
各选最多 32 条。需能在两端各避开 30 帧后从最长匹配平台取出 48 帧，
且增加 192 帧后仍能放入原输入宽度。入选条件不使用原预测偏差。
`panel.tsv` 给出同一批 read 和插入位置，按原始 sample 坐标左闭右开。
只在内存里修改输入副本和辅助头特征。先核验未干预回放，长度绝对偏差
不得超过 0.01 nt，逐帧 Gate、Rate 绝对偏差不得超过 0.001。

1. P1 交换或平均二倍上采样后的每个完整特征对，保留奇数末帧和 padding。
   在相同位置以原始 Gate 筛选中段，`switched_pct` 表示相对原输出跨越 α 的
   帧比例，`flips_pct` 表示干预后相邻帧高低交替比例。结合
   `fixed_gate_delta_nt` 和 `total_delta_nt` 分辨 Rate 与 Gate 的联合变化。
2. P2 在归一化信号副本的匹配平台内重复同一个 48 帧片段，额外插入
   48、96、192 帧。原计时保持不变，更新 padding mask 后重新编码。
   `response` 为软 Gate 总和的净变化除以插入的帧数。
   用 `inserted_gate_sum`、`prefix_change` 和 `suffix_change` 分辨新帧被
   忽略与原帧被压缩。重复和拼接本身可能改变信号特征。

两项均输出 `probe.tsv` 和 `probe_summary.tsv`。干预结果描述模型响应，
不能直接说明真实更长的 Poly 会产生相同响应。不得对修改后的输入用原构建
长度评价准确率。

## 合成测试

```bash
PYTHONPATH=.:src:src/bonito:diagnostics/v5b_gate_diagnostic:diagnostics/v5b_length_mechanism:diagnostics/v5b_length_followup \
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
src/bonito/.venv/bin/python -B -m pytest -q -p no:cacheprovider \
  diagnostics/v5b_length_followup diagnostics/v5b_length_mechanism diagnostics/v5b_gate_diagnostic
```
