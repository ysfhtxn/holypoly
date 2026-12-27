# V5-C 第五阶段 · Gate 随有效时长的变化

入口使用第四阶段 `v5c_gate_duration` 的完整 `all` 归档。沿用 C2 和 C5 的
2,048 步微调终点，冻结推理。标称长度上限分别为 150 和 100 nt。
仅用 validation，不训练、不改标签、loss 或生产代码。所有标称长度来自构建弱标签，
暂定电流平台仅用于选取干预位置，合成延长结果不能解释为真实超长 Poly 准确率。

## 运行

在运行机器同步代码，保留原外部结果树、信号缓存和可信的终点权重。配置
`configs/local.yaml` 或导出 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。
从仓库根目录运行。每次正式写入使用新名字。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_transition/run.sh
src=duration-20261227T044623Z
name="transition-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 预检只读归档表和文件属性。日志中的 `sliding windows` 来自第四阶段坐标校验，
  本次不重跑其滑窗。指定 `--run` 才创建外部结果。
- P0/P5 用 CPU 分析 6,996 条归档记录。P1–P4 正式回放每模型 64 条，
  小样本使用原标称 150 nt 的 16 条完整批次，CPU 分析范围不变。
- 预计每次 GPU 运行访问 3,405 MiB 信号缓存和 687 MiB 终点权重，
  含校验约 5–9 GiB 逻辑读取。小样本和正式分别粗估 2–6、5–20 分钟，
  建议单张 24 GiB RTX 3090、16 GiB 主机内存、1 GiB 外部空间。耗时为
  参考第四阶段的估计。CPU 单独运行仅需约 23 MiB 归档表及对应校验读取。
- 若只跑分组，可在设置上述变量后使用下列命令，跑过 `all` 无需重复。
  单项也可将分组名改为 `p0` 至 `p5` 并更换输出名。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --run
bash "$diag" gpu --source "$src" --name "$name-gpu" --run
```

输出写入 `<work_root>/<results_dir>/v5c_gate_transition/<name>/`。
先看 `complete.json` 和 `p0_summary.tsv` 至 `p5_summary.tsv`。失败时看终端
及 `failure.json`。所有逐 read 表仅保存在外部工作目录。

## 分析说明

### P0 · 自然信号中的时长和帧数

非零构建在 200–500 帧范围内每 10 帧分组。区间左闭右开，500 单独保留，
-1 和 501 分别表示低于或高于该范围。时间由每条记录的采样率和实际样本数换算。
`close_1nt` 为与第四阶段时长模板相差不超过 1 nt 的比例，`close_frame`
比较实际 Gate 总和与模板帧数，避免速度换算影响。C2 模板为全部 T 帧，
C5 为 floor(T/2) 帧，各自保留已学的全局 α。

`p0_pair_summary.tsv` 内两类配对都限定相同标称长度和采样率，以组内排序
首尾配对，每种方法内不复用。差值为右侧减左侧。

- `same_frames` 固定 T，右侧候选等效长度至少多 10 nt。末帧可有 0–5 个样本差异。
- `same_equivalent` 固定四舍五入到整数的候选等效长度，右侧至少多 20 帧。

在本轮相同采样率下，帧数和原始时长几乎完全共线。配对用于区分它们与速度
校正后等效长度的关联，不能单独分离时间和帧数的因果效应。

### P1 · 同一 read 的连续长度扫描

取最长暂定平台中点，在固定 12,000 samples 输入中从原信号独立构造
200–500 帧的 31 档输入。缩短时从中间删除，延长时循环使用中点左侧
48 帧信号，不改变两端和 `s_local`。编辑按 12 样本对齐，保持奇偶相位和
原始尾帧。实际有效帧数为 `target` 或 `target-1`，以 `valid_frames` 为准。
`sample_delta` 的符号指示延长或缩短。重复拼接可能引入人工周期。

`step_response` 为相邻档预测增量除以等效 nt 增量。查看 `p1_crossings.tsv`
中首次偏离模板超过 1 nt 的位置、持续至最后一档的偏离起点及返回次数。
缺失起点表示网格内没有对应事件。若首档已偏离，真实起点可能更早。
这些是实测网格上的描述量，不能直接当成模型的固定阈值。

### P2 · 有效时长与 Padding 的交叉实验

选择 240、320、400 帧目标，分别在对齐宽度之后加 0、768、1536、3072、
6144 个零样本。对同一 read，五种余量分别在三个目标长度上保持不变。
`native_nt` 是同一编辑信号按 12,000 samples 宽度计算的值。
`delta_nt` 是缩短输入宽度后的预测减去该值。`interaction_nt` 是同一
余量相邻长度档的 `delta_nt` 之差。首档的差分量为 NA。

### P3 · 分层恢复原有信号的特征

对每条 read 比较 240→400 档，先逐样本验证两侧保留段完全相同。每次仅
在一层把保留段对齐替换为短输入的激活，新增段和 Padding 保持长输入的激活，
重新运行下游网络。包括卷积前端、中间和末层 Transformer、上采样、长度
TCN 投影和各残差块。Transformer 以 12 样本 token 对齐，TCN 以 6 样本帧对齐。
`restored_nt` 是相对未干预长输入恢复的保留段贡献，`residual_abs_nt`
是保留段与短输入的剩余绝对差，另看 `inserted_change_nt`。最终块恢复
属于对齐校验，各层恢复量不能相加或直接归因于单一层。

### P4 · 信号统计特征

在第四阶段的同一 288 样本位置，从同 read 的参考头背景转移均值、方差、
归一化傅里叶幅度谱、相位、均值加方差或完整信号。均值和标准差为归档
标准化信号单位。频谱与相位实验均保留原窗口均值和标准差。脚本核对完整
背景条件是否重现上一轮的回归和状态。查看窗口内外贡献和状态变化。
这些合成信号的边缘和波形可能偏离自然分布。

### P5 · 等时长零与非零配对

左侧为标称 0 nt，右侧为非零。同一采样率和完全相同的原始样本数内，
按标识符排序，依次选剩余候选中局部速度最接近的一条，不复用。
`p5_support.tsv` 保留未配对组，`p5_by_speed.tsv` 另按局部速度差是否
不超过 1 sample/nt 分层。`gate_tied` 表示平均开度绝对差不超过 0.001。
`both_status_agree` 表示左侧判零且右侧判为存在 Poly。failure 和零单独记录。
