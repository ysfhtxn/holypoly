# HEK293T 近零长度预测抽查

本目录用于核查已有 cDNA 预测中的近零长度和 `zero_nt` 状态，判断其是否值得作为
后续伪负例研究的候选。不会仅凭模型输出赋予训练用 0 nt 标签。

用户明确指定本次所有输出和中间结果保存在项目根目录的这个独立目录；这是本次
诊断对默认外部 work root 输出位置的例外。真实 read 清单、输入路径、统计、日志、
图片、缓存和结论均放入 `outputs/<运行名>/`，该目录已 Git 忽略。
不复制原始 BAM/POD5，不修改历史结果、生产代码、训练 manifest 或 checkpoint。

## 目录

```text
diagnostics/hek293t_zero_nt_review/
├── README.md
├── prepare_review.py          # 只读预测表，固定种子整理抽查清单
├── audit_reads.py             # 有界 BAM 扫描、100 条信号与证据核查
├── render_review.py           # 从已保存证据生成十页信号图与浏览索引
└── outputs/
    └── <运行名>/
        ├── selection/        # 100 条 read 清单及原预测字段
        ├── metadata/         # 输入来源、哈希、抽样规则与统计
        ├── reports/          # FINAL_REPORT.md、final_review.tsv、图文索引
        ├── bam_audit/        # 候选序列和 moves 核查
        ├── signal_audit/     # 信号统计及降采样展示，不保存完整原始信号
        ├── figures/
        ├── logs/
        └── cache/
```

## 当前范围

首先只读已有 `prediction/predictions.tsv` 和 `prediction/summary.json` 整理清单。
100 条抽查按固定种子在四个互斥组内随机选取：严格为零 6 条，
非零且 <1 nt、状态为 zero_nt 的 34 条，非零且 <1 nt、状态为 poly_present 的
40 条，以及 1–5 nt（不含5）的 20 条。不按 read ID 手工挑选。

这是针对问题的分层抽查，不代表总体比例；不得将抽样结果直接外推到全部 read。
所有入选 read 初始均为 `not_reviewed`；最终分类见 `reports/final_review.tsv`。
未找到候选或长度为空的 read 不归入本次近零预测组，更不补成0。

已按用户授权完成100条序列、move坐标、原始信号核查及十页图的逐条检查。
BAM仅顺序检查前49,806条记录，找到全部100条后停止；POD5仅读取所选100条。
结果为：候选伪负例0条，短叫出片段或观测边缘接触14条（暂不加入0 nt训练），
未确认86条。未赋予任何新的训练标签，未加载模型、未使用GPU、未启动训练。
`metadata/visual_review_log.json` 记录图页覆盖，最终结论见 `reports/FINAL_REPORT.md`。
原始 `review_results.tsv` 保留计算筛查快照，其 pending 字段由最终表补充。
后续扩大范围必须先报告规模；全量扫描须另获明确授权。

复现初始选样（输入结果目录需显式指定，输出须位于本目录 `outputs/`）：

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  diagnostics/hek293t_zero_nt_review/prepare_review.py \
  --source-results <已有cDNA结果目录> \
  --output-dir diagnostics/hek293t_zero_nt_review/outputs/<新运行名>
```
