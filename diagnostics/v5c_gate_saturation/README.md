# V5-C 第六阶段 · 长信号饱和与标称零组的区分

沿用第五阶段完整 `all` 归档及其 C2、C5 微调终点。只在 validation
上冻结推理，沿用构建标称弱标签、暂定平台、原始 sample 左闭右开坐标和原
`s_local`。不训练，不读 test，不改生产推理。合成延长只能说明响应特征，
不能据此判断真实超长 Poly 的准确率。

## 在运行机器上执行

从仓库根目录运行。同步本目录和已有诊断代码，保留第五阶段所用的外部结果树、
信号缓存及可信 checkpoint。使用原来的 `configs/local.yaml`，或设置
`HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`。环境变量优先。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_saturation/run.sh
src=transition-20261227T055936Z
name="saturation-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 推荐 `all`，模型按顺序加载，复用相同的信号、预测和激活。每次运行均需新名字。
  可将 `all` 换成 `long`（P0–P3）、`pairs`（P4–P5），也可以直接用 `p0`
  至 `p5`。单独运行每项会重复读取和校验。
- 预检只使用归档表和文件属性。日志的 `sliding windows` 来自复用的坐标检查，
  不会重跑滑窗。只有 `--run` 会启动推理并写文件。
- P0–P3 每模型 64 条，smoke 使用原批次的 16 条标称 150 nt read。P4–P5
  从等时长且局部速度差不超过 1 sample/nt 的 400 对中，使用归档随机种子、
  无放回抽取 64 对。smoke 使用同一排列的前 8 对。正式共 192 条，smoke 32 条。
- 单次运行涉及 3,405 MiB 缓存和约 687 MiB 权重，含校验和分段寻址粗估
  5–9 GiB 逻辑读取，仅取选定的信号片段。参考第五阶段实测，单张 24 GiB
  RTX 3090、16 GiB 主机内存，预估 smoke 2–5 分钟，正式 5–15 分钟，
  每次建议预留 1 GiB 外部空间。真实耗时取决于存储和 GPU。
- 输出在 `<work_root>/<results_dir>/v5c_gate_saturation/<name>/`。先检查
  `complete.json` 和 `p0_summary.tsv` 至 `p5_summary.tsv`。异常中断时查
  `failure.json` 和终端。参数、种子、归档哈希和版本见 `plan.json`。

## P0–P3 · 长信号

沿用第五阶段的 `resize` 和同一 12,000 samples 输入宽度。400、450、500
是目标帧数，保留原奇偶相位后实际有效帧数为目标值或目标值减 1。
每个测试点对照第五阶段的长度、状态、样本数和平均 Gate。模型 stride
为 6 samples，每个 Transformer token 对应 2 帧。

| 项目 | 操作 | 首先查看 |
| --- | --- | --- |
| P0 | 将 400→500 帧的读出变化拆成新增段、保留前段和保留后段 | `delta_nt`、`inserted_nt`、`prefix_delta_nt`、`suffix_delta_nt` |
| P1 | 逐层把长信号的前后保留区替换为短信号的对应激活，分别重跑下游 | 1–18 层的 `residual_abs_nt` 和 `restored_nt` |
| P2 | 在第 1、9、18 层分别干预前段、后段、两者、Padding 和新增段 | `region`、`inserted_change_nt`、`length_change_nt` |
| P3 | 在 400、450、500 帧分别增加 0、768、1536、3072、6144、7680 个零样本 | `abs_delta_nt`、`shift_gt1`、`shift_gt10`、`interaction_nt` |

P0 逐样本检查两侧保留段一致，再检查长度增量与三个分量之和。P1/P2 的
`restored_nt` 是保留段相对未干预长输入的有符号变化，`residual_abs_nt`
是保留段相对短输入的剩余绝对差。两者与新增段效应分开记录。不同层的恢复量
不能相加。Padding 按有效区末端对齐。新增段没有短信号对应位置，因此
`insert_zero` 只将新增 token 的激活置零，测量敏感性。P3 的 `delta_nt`
以同一条编辑信号在原始宽度下的预测为基准。相邻档的差分首行是 NA。

## P4–P5 · 配对对照

两项使用相同的自然信号，按 read ID 对照第五阶段原生输出，配对内原始
样本数和采样率相同，左右分别为标称零与非零。两模型共用抽样顺序。

- P4 对卷积、每层 Transformer、上采样和两个 TCN 分支计算有效位置的均值，
  并比较 sigmoid 前后 Gate、完整奇偶帧对和状态 logits。每次留出一整对，
  在其余配对上求“非零减零”的平均向量。`delta` 是留出对差向量与此方向的
  余弦，零向量记平局。该指标衡量不同配对的方向一致性，只能反映所选表征
  与读出方式下的区分能力。
- P5 直接比较 Gate 均值、原始回归值以及两个分支和融合后的
  `poly_present - zero_nt` logit 差。`delta` 为非零组值减零组值。
  `gate_tied` 使用与上轮一致的 0.001 容差。状态由两分支 logits 相加后
  三分类决定，分别保留判零、failure 和判零但回归超过 10 nt 的记录。
- 两项 `pair_score` 均对正值计 1，精确平局计 0.5，负值计 0。
  P4 与 P5 的差值定义不同，需结合方向和效应大小解读。该对照主要覆盖
  短信号。逐对记录见 `p4_pairs.tsv` 与 `p5_pairs.tsv`，不保存完整激活。

