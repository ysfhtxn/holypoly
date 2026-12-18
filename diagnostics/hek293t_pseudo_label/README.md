# HEK293T <5 nt 模型伪标签配对实验

该实验由用户明确授权，将已有 `predicted_length_nt < 5` 的成功预测候选暂编码为
`zero_nt`、长度目标0；来源为 `model_pseudo_label`。这不改变正式标签定义，
不证明真实尾长小于5 nt，也不覆盖此前零长度抽查的证据结论。

所有真实清单、派生 manifest、日志、checkpoint、预测与报告位于显式指定的外部
work root 独立目录。代码不扫描 BAM 或 POD5 UUID 全集，不改原始数据或 Bonito。

## 固定方案

- 种子20260923。原训练数据按7个标称组各抽200条，总计1400条，继承原 train。
- 排除已有历史 manifest 的 validation/test read 后，在成功且有限、非负、
  `<5 nt` 的模型预测中均匀随机抽取最多200条。原预测全部字段保留。
- 原 validation 3500条保持不变；不使用 test 信号、预测或指标。
- 两组从源预测使用的同一 checkpoint 初始化，均重建相同 AdamW optimizer。
  各训练一轮，原训练 read 顺序、原 reference-head 序列流和更新次数完全一致。
- 原 length Huber(delta=10 nt)、shared status CE、native CTC-CRF 权重1/1/0.1；
  sum pooling，最后一个 Transformer 层和 Poly heads 可训练，原 CRF 参数冻结。
- 伪标签每条恰好训练一次，分散加入原更新。其 length/status 平均 loss 乘以
  `0.1 * n_pseudo / n_original` 后反传，保持每条伪标签为原样本的0.1倍权重。
  不改变原数据或原 basecalling 更新预算；不为无可靠参考 head 的 HEK293T
  候选制造序列真值。location 始终忽略。
- 伪标签使用源预测的 raw-sample 左闭右开候选区间及12000-sample右侧padding，
  不伪造 head 边界、标称长度、观察长度或完整性。

实验专用 `PolyTrainingRecord` 直接用于有界 loader，不通过正式 v4 manifest
解析器，也不把伪标签伪装为构建标签。派生原数据 sequence manifest 保留原始
序列/区间/split，重新绑定本次派生原数据 manifest SHA256，并保留完整来源链。

## 运行

在根目录使用独立 Bonito 环境。先运行不带 `--run` 的准备步骤：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
src/bonito/.venv/bin/python diagnostics/hek293t_pseudo_label/run_experiment.py \
  --config configs/local.yaml \
  --source-results <existing-HEK293T-prediction-directory> \
  --output-dir <new-directory-inside-work-root> \
  --review-report <prior-review-report-relative-to-project-root> \
  --batch-size 1
```

检查规模和 `plan.json` 后，在相同命令前设置 `CUDA_VISIBLE_DEVICES=<single-id>`，
末尾追加 `--run`。本实验使用训练batch=1、验证batch=8（`--eval-batch-size`）、
每组1400次更新，输出两份完整checkpoint。
脚本限制该进程的 PyTorch allocator 不超过显卡内存的24%，不自动选择GPU。
开始前必须检查空闲显存；其他进程负载变化仍可能导致OOM。

## 解释

0组共享状态 `zero_nt` 比例作为弱标签召回，20组共享 `zero_nt` 比例作为误判零率。
同时报告回归 `<5 nt` 比例，避免状态分支与长度分支混淆。
100/150组使用未门控回归的相对标称偏差及低于标称超过10 nt的比例检查低估。
所有偏差都是构建弱标签一致性诊断，不是逐read真值准确率。

这是一次固定种子的小规模对照。可靠1–4 nt对照缺失，不能用它验证5 nt分界。
仅当0组改进且20组误判及长尾低估没有恶化时，才有继续验证的依据；
不根据本轮 validation 改阈值、选权重或再训练。

两组完成后生成报告及冻结参数审计：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
src/bonito/.venv/bin/python diagnostics/hek293t_pseudo_label/report_results.py \
  --output-dir <completed-experiment-directory>
```
