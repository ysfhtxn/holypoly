# 临时诊断：候选边界、信号时长与长度预测

此目录用于一次性检查，可整体删除。生产网络、训练入口和已有结果不修改。
按用户本次明确要求，所有检查结果均保存在本目录的 `outputs/`，覆盖原有
“真实 read 明细写入外部 work root”的默认位置规则。`outputs/` 已 Git 忽略，
不得提交真实 read ID、路径或信号轮廓。未复制原始 POD5/BAM 文件。

先读 [三步最终结论与图](outputs/step3_feature_ablation/INTERPRETATION.md)，
阶段性发现汇总见 [本次结论](FINDINGS.md)。最初诊断报告在
`outputs/current_epoch6/REPORT.md`，图在同级 `figures/`。

后续顺序和进度见 [PLAN.md](PLAN.md)。第一步的构建/边界核查脚本为
`audit_construct_boundary.py`，合成测试在 `test_boundary_audit.py`。
元数据预检位于 `outputs/step1_metadata_preflight/`。用户确认后已完成两份 BAM
各一次只读扫描；第一步结论见
[BAM 核查解读](outputs/step1_bam_audit/INTERPRETATION.md)，逐 read 审计与源证据
也在同目录。`interpret_boundary_evidence.py` 仅复用已导出的证据，核对补充比对
在主序列上的区间，不会再次扫描 BAM。

第二步已完成：[head 时长参照解读](outputs/step2_head_speed/INTERPRETATION.md)。
`probe_head_windows.py` 在一次已授权的 Dorado BAM 扫描中，仅提取 1,479 条
validation read 的 head/move 坐标，未读取 POD5。`analyze_head_windows.py` 使用
这些导出表检查多窗口组内一致性、共享 motif 和同 read 子集的归一化敏感性。
压缩坐标保留在该输出目录，后续细查无须再次扫描 BAM。

第三步已完成：[小规模特征对照及最终结论](outputs/step3_feature_ablation/INTERPRETATION.md)。
`prepare_feature_ablation.py` 在已授权的一次 BAM 扫描中补齐小 train/validation 特征；
`fit_feature_ablation.py` 仅用 train 拟合三组 Huber 样条回归，并做配对打乱控制；
`plot_feature_ablation.py` 输出总览及箱线图。未改变生产模型，不读取 POD5 或使用 GPU。
结果和完整方法见报告，最终图在 `outputs/step3_feature_ablation/figures_v2/`。

最初诊断流程（下列“不扫描 BAM”仅指最初阶段；后续扫描见上文）：

1. 父环境读取指定的长度清单、配套 head 清单、已有预测表。
2. 核对候选、raw edge 与模型输入上限；构造 head 每碱基时长代理。
3. 用 train 拟合两个简单线性时长基线，只在 validation 报告结果。
4. 在 validation 的 60/80/150 nt 各取 10 个时长分位数 read。
5. Bonito 环境仅按指定 UUID 读取这 30 条信号，导出统计和降采样轮廓。
6. 父环境绘图、生成报告；无 GPU、无模型推理、不扫描 BAM/POD5 全量 read。

`current_epoch6/` 分析了 35,000 条长度记录、34,429 条 head 记录和 3,500 条
已有 test 预测。信号抽查共 536,134 samples，int16 解码约 1.1 MB，涉及两个 POD5。
分位数抽样刻意包括极端候选，不能用来估计总体异常率。metadata 的完整性字段
仍是未知，不把形态检查当生物学定位真值。

复跑（环境变量提供实际根目录，三个输入路径相对于 work root）：

```bash
bash diagnostics/length_boundary_duration/run.sh \
  metadata/<dataset>/manifest.tsv \
  metadata/<dataset>-reference-head/sequence_manifest.tsv \
  results/training_evaluation/<run>/<test-output>/predictions.tsv
```

每次创建新的 `outputs/check-<时间>-<PID>/`。如果只需重新画图：

```bash
.venv/bin/python diagnostics/length_boundary_duration/plot_report.py \
  --output-dir diagnostics/length_boundary_duration/outputs/current_epoch6
```

本目录所有输出，包括 matplotlib cache，都留在 `outputs/` 下。
没有安装依赖，没有修改 Bonito 子模块，没有写入原始数据目录或历史实验目录。
