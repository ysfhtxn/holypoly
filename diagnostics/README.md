# 项目诊断实验

**[V5-A 至 V5-B 诊断总报告 · 2026-12-23](v5_review_20261223/README.md)**
汇总本轮 15 个专题和 15 张带图注的结果图，涵盖数据分层、训练对照、门控、
状态、长度分解与外推限制。下文的历史输出约定不适用于这份报告，
报告只收录汇总图，逐 read 数据和可编辑图保留在外部工作目录。

本目录汇总独立诊断代码及其全部输出。按用户要求，真实 read 审计明细、图表、
缓存和日志也留在各实验的 `outputs/`，不复制原始 POD5/BAM；整个目录 Git 忽略。
这是对默认外部 work-root 输出规则的明确位置例外。生产模型与数据定义不在此修改。

| 目录 | 用途 |
| --- | --- |
| [v5a_epoch15_validation/](v5a_epoch15_validation/REPORT.md) | V5-A 与第 15 轮验证预测的五项分析，含 Tier、风险、连续指标、0 nt 和多因素对比。该目录的 outputs 链接到外部工作目录 |
| [epoch15_speed_correction/](epoch15_speed_correction/README.md) | 第 15 轮速度与积分诊断归档、半强度及可靠性校正的同次采集与跨来源验证 |
| `dataset_quality_audit/` | 分层信号抽查、质量审计、标签证据与捷径对照 |
| `head_free_qc_training_review/` | head 外整段训练结果、状态清零与 60/80 nt 信号证据核查 |
| `length_boundary_duration/` | 历史候选边界、head 速度及特征消融 |
| `generic_nonpoly_reference/` | 历史通用窗口时间参照 |
| `signal_weak_localization/` | 历史完整信号弱监督定位 |
| `hek293t_zero_nt_review/` | 历史近零预测复核 |
| `hek293t_pseudo_label/` | 历史伪标签实验 |

原根目录 `diagnostics_*` 已整体迁入，文件在迁移前后按相对路径、大小、mtime 核对。
可执行代码和说明的入口路径已更新；历史输出保留原始 provenance，其中旧绝对路径
是当时的记录，不自动改写成新的历史事实。迁移清单位于
`dataset_quality_audit/outputs/migration.json`。
