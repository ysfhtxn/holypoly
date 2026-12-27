# V5-C 第七阶段 · Gate 位置效应与状态读出对照

从第六阶段完整的 `all` 归档恢复 C2、C5 的同一组冻结终点。使用 validation
和构建标称弱标签，保留原始坐标、计时、loss、模型和生产解码。每次运行创建新目录。
合成长度响应不能衡量真实超长 Poly 准确率。当前 validation 内留出的评估子集
仍属于探索性分析。

## 在运行机器上执行

从仓库根目录启动。沿用第六阶段的 `configs/local.yaml` 或导出
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。保留原归档树、缓存、可信权重
和 `training_evaluation/v5a_epoch15_validation` 的验证审计文件。
推理使用 Bonito 虚拟环境。P0 通过父项目的 `.venv/bin/python` 调用 Matplotlib。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_readout/run.sh
src=saturation-20261227T062801Z
name="readout-$(date -u +%Y%m%dT%H%M%SZ)"
size=(--full-validation)
echo "$name"

bash "$diag" all --source "$src" --name "$name" "${size[@]}" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" "${size[@]}" --run
```

执行前改成 `size=()` 即为快速版。任一环节失败会停止后续命令。
`--dry-run` 只检查只读归档与文件属性。日志里的 sliding windows 来自继承的
坐标校验。只有指定 `--run` 才读取缓存信号并启动推理。

| 规模 | P0–P2 长信号 | P2 配对 | P3–P5 校准 / 评估 | 合计不同 read | 预估耗时 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `--smoke` | 16 | 8 对 | 28 / 28 | 87 | 1–4 分钟 |
| 默认快速 | 64 | 64 对 | 448 / 448 | 1,065 | 3–9 分钟 |
| `--full-validation` | 64 | 64 对 | 3,499 / 3,497 | 6,996 | 15–30 分钟 |

表中数量来自当前归档预检。每模型各一次，P3–P5 共用自然信号推理。
每次运行的缓存文件合计约 3,405 MiB，模型约 687 MiB，含校验和寻址预计
5–9 GiB 逻辑读取。建议单张 24 GiB RTX 3090、16 GiB 主机内存，每次预留
1 GiB 外部空间。时间按上轮吞吐估算，实际取决于机器和存储。

若需单独排查，入口支持 `p0` 至 `p5`、`long`（P0–P2）和
`natural`（P3–P5）。例如已跑快速版时可仅扩大后半部分。

```bash
bash "$diag" natural --source "$src" --name "$name-natural" --full-validation --run
```

## 如何查看

输出目录为 `<work_root>/<results_dir>/v5c_gate_readout/<name>/`。先看
`complete.json`、`plan.json`、`p0_gate_heatmap.png` 和各项
`pN_summary.tsv`。发生异常时检查终端和 `failure.json`。

### P0–P2

* P0 将 400 帧与 500 帧输入中原样保留的区域逐帧对齐，检查前后段和
  新增段的贡献与第六阶段一致。热图横轴为较短编辑信号中的帧坐标，黑点
  标出插入位置，红色表示延长后 Gate 降低。新增区域从热图中省略。
  `p0_frames.tsv` 记录对应的短、长帧下标和距长信号末帧的距离，起点为 0。
  `abs_start_gap` 与 `abs_end_gap` 分别按起点和终点对齐后计算 Gate 绝对差。
  它们可能比较不同内容。相同内容的有符号变化见 `gate_drop`。
* P1 使用同一段 600 samples，在第 80 帧、原切点和第 360 帧插入。比较复制
  和随机化傅里叶相位两种方式。相位随机化保留幅度谱，两模型使用同一随机种子。
  `first64_delta_nt`、`last32_delta_nt` 比较固定两端，`vs_original_nt`
  比较新的干预与原始 500 帧对照。早、晚插入是位置控制，可能落在暂定平台外。
* P2 在两个长度档及第六阶段的等时长零与非零配对上，报告奇偶帧的 logit、
  Gate 开度、饱和比例及局部导数。在 β=0 且无退出偏置时，每帧长度对
  该帧 logit 的导数为 `6 × α × g × (1−g) / clamp(s_local)`。
  `derivative_nt` 为选中帧的导数之和，表示共同改变这些 logit 时的局部响应。
  另有 float64 参考值。这里没有计算训练 loss 对模型参数的梯度。

### P3–P5

每个标称长度内固定种子打乱，交替分配给校准和评估子集。快速版每组取前
64 条校准和前 64 条评估，扩大规模时保留每条 read 原角色。正式评价只看
评估侧。快速版评估侧有 7 条 V5-A 困难负样本，完整验证版有 44 条。

* P3 比较电流 MAD、暂定平台覆盖率、卷积前端以及 Transformer 第 1、3 层。
  在有效 token 上取均值，使用校准子集两类质心之差作投影方向。各特征只在
  校准侧选阈值，目标为零组和非零组状态一致率的等权平均。困难负样本沿用
  V5-A 的 `zero_control=hard_negative`。
* P4 使用 `w × Location logits + (1−w) × Length logits` 做三分类。
  w 从 0 到 1，间隔 0.1。0.5 对照原共享状态。仅在校准侧选取平衡一致率
  最高的权重，平分时优先接近 0.5 的权重。跨权重比较时先看
  `calibrated` 与 `equal`，并检查误判零及 failure。分支 logits 单独留档。
* P5 比较连续回归、各固定权重及校准方案。判零时模拟输出 0 nt，判存在时
  使用原始回归，failure 保留为缺失。容差比例以全部评估行为分母，失败计未命中。
  偏差与绝对误差均相对构建标称值，按有输出的行统计。重点看
  `positive_called_zero`、`positive_harmed` 和 `zero_corrected`。
  `p3_archive.tsv` 和 `p5_archive_by_length.tsv` 是全量归档背景统计，
  与主表中的留出评估分开报告。

