# 诊断计划与当前进度

用户要求：记住顺序，先做第一步；所有过程和结果留在本目录，由用户决定清理。

1. **已完成本轮抽查：构建匹配、head 边界和完整性证据核查。**
   - 延用 `outputs/current_epoch6/signal_selection.tsv` 的 30 条 validation read，
     不根据 test 误差重新挑样本。
   - 核对 Bonito 原 chunk 的构建归属、Dorado 主/次/补充比对、参考标称长度。
   - 重算 terminal head anchor 与 move 坐标，对照原 manifest。
   - 检查 head 后序列、连续 A 片段及其 provisional signal 区间；观察值不当真值。
   - 对极短/复杂长候选结合已有信号图给出证据等级，不直接修改标签。
   - 用户已明确同意扫描；两份 BAM 各顺序读取一次，共 3.78 GiB、约 74 秒。
   - 30/30 构建主比对一致、旧候选与 head 坐标全部重现；不等于独立定位真值。
   - 150 nt 极短候选仅 67 samples、Dorado 尾部 AA；存在截断/弱标签适配风险。
   - 80 nt 极长候选 10,299 samples，head 后 889 bases 中有 813 bases
     获得另一构建反向补充比对支持；存在额外内容混入候选的证据。
   - 没有证明逐 read 生物学完整性、没有估计总体异常比例，未修改任何标签。
   - 报告：`outputs/step1_bam_audit/INTERPRETATION.md`；原始审计表和证据同目录。
2. **已完成本轮验证：head 时长参照的多窗口与共享 motif 检查。**
   - 用户确认后，Dorado BAM 再只读扫描一次，3.12 GiB、约 64 秒。
   - 仅分析 60/80/150 nt 的 1,479 条 validation read；不分析 train/test，不读 POD5。
   - 参考预先确定四个互不重叠 96 bp 窗口、嵌套的 32 bp 核心和共享短 motif。
     窗口失配/质量不足直接记录，不搜索替代窗口；可用率已报告。
   - 相同 motif 上 60/80 的时长率中位数之比仍为 1.38–1.40；多窗口中也有一致
     时间因素，但 60 nt 组内窗口相关性较弱。不能把差异全解释成统一局部速度。
   - 在同一 read 子集上，候选/head 时长归一化改善 60/80 描述性排序；
     相同末端 motif 从 0.417 到 0.698，多 32 bp 窗口完整子集从 0.419 到 0.800。
     这些不是预测准确率，没有训练模型或验证正式 MAE 改善。
   - 80/150 的同 motif 和旧自适应窗口会给出相反的组间时长率顺序，说明上下文/
     位置仍重要；移除最大五个 move 分配时长后 60/80 差异仍在，不归因为少数点。
   - 解读：`outputs/step2_head_speed/INTERPRETATION.md`，数据表与可复用坐标同目录。
3. **已完成：小规模时长特征对照。** 原 train 各组取 200 条共 1,400 条，
   在 3,441 条 head 配对 validation 上比较，不使用 test 拟合或选择阈值。
   - 用户授权后，Dorado BAM 只读扫描一次约 3.12 GiB、67.16 秒；新增提取
     3,362 条，复用第二步 1,479 条；无 POD5/GPU/神经网络参与。
   - 同类小型 Huber 样条回归：A 仅时长、B 加 head、C 再加比值。
     validation 平均绝对标称偏差分别为 24.74/21.30/19.35 nt。
   - C 组内打乱 head 配对后为 22.18 nt；逐 read 配对有价值，组级线索也存在。
   - 60/80 倒置缓解，150 仍低估，0 nt 仍严重高估；不能推为真实局部速度校正。
   - 最终解读及图：`outputs/step3_feature_ablation/INTERPRETATION.md`。

本轮只拟合小型 CPU 表格回归，不进行神经网络训练、不加载 checkpoint、不用 GPU，
不扫描 POD5 全量信号。
生成文件只能位于本诊断目录，原始 BAM/POD5/FASTA 和历史结果只读。
三步均已完成；保留原候选时长和 head 参照的不确定性，没有修改标签或生产网络。
