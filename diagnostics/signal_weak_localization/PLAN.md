# 小型完整信号弱定位验证

2026-11-09 用户确认执行：210 条完整 read、GPU 0、冻结原始 encoder、独立 head，
length Huber + 平衡有/无 Poly BCE + 稀疏/连续约束；保留原标称标签与 0 nt 定义。
所有输出留在本目录，覆盖默认外部 work root 约定；原始输入只读。

1. 合成测试：完整分块覆盖、stride/bin 坐标、padding、有限 loss/backward、
   checkpoint state roundtrip、无跨 split 重复、候选边界不进入输入、等宽随机遮挡。
2. 固定原 manifest train/validation 每组 20/10 条；不使用 test、BAM 或旧联合权重。
3. 对完整 raw signal 提取冻结 Bonito 特征，空间分辨率为 48 samples/bin。
4. 固定三种子、100 epochs，小 head 与不使用 gate 的长度求和对照；不按 validation
   选 epoch，不更改已确认 loss 权重。
5. 在 validation 每组 2 条做等宽原始遮挡与平移分块检查；三种子空间一致性使用
   已保存的 gate，无额外原始数据扫描。
6. 全量保留 70 条 validation 预测，报告 0/20/150 nt 和所有长度组、跨种子差异。
   gate 区间属于假设，不作为定位真值。失败 read 记录原因并中止，不静默删除。
7. 交付汇总、图和可重跑脚本；不将本次小型同批开发验证解释为任意 cDNA 泛化。

解释边界：若回归较好而 gate 弥散、不一致或遮挡与随机差不多，下一步应加强
可辨识性实验和独立干扰/负样本，不直接把软 gate 接入正式推理。即使三者较好，
仍需独立边界证据，或能区分真正 Poly 与内部 A-rich/接头的验证。
