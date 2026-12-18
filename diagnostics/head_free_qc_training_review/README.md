# Head-free 平台 QC 训练结果诊断

只读核对已有预测、manifest、训练日志，并按明确的 read ID 清单抽查最多 60 条
POD5 信号。不训练、不加载 checkpoint、不改标签或生产代码、不扫描 BAM。
所有指标都是对构建标称弱目标的一致性，不代表逐 read 真实长度准确率。

目录组织：

```text
head_free_qc_training_review/
├── audit.py                       # 元数据完整性、状态与长度关系、抽样清单
├── probe_signals.py               # Bonito 环境定点读取、显示包络与测量
├── render_signals.py              # 父环境绘图，不新增跨环境依赖
├── evidence_details.py            # 覆盖比例、组内相关性及逐文件速度摘要
├── test_audit.py                  # 轻量 synthetic 测试
├── test_shared_status_contract.py # 实际 loss/decoder 的 CPU synthetic 验证
└── outputs/<run>/
    ├── REPORT.md                 # 中文判断及其证据限制
    ├── metadata/                 # 对齐后的表格、摘要、抽样理由
    ├── plots/                    # 状态对照与 60/80 组分布图
    ├── signals/                  # HTML 浏览入口、逐 read PNG、PDF、显示包络
    └── logs/                     # 命令和检查输出
```

`diagnostics/` 已被仓库 Git 忽略。按用户本次明确要求，诊断产物留在此处，
作为默认外部 work-root 规则的位置例外。原始 POD5/BAM/模型不会复制到这里。

路径全部由 CLI 显式提供。先运行 `audit.py --help`，传入外部 work/data 根目录、
本次 `head_free_qc` 目录、`test-best-validation` 目录及新的 `outputs/<run>`。
然后使用 Bonito 独立环境运行 `probe_signals.py --output-dir ... --data-root ...`，
最后使用父环境运行 `render_signals.py --output-dir ...`。显示分箱保留 min/max；
测量使用原始未降采样信号，不将显示包络用于判定。

共享状态清零结果仅是根据已保存状态计算的描述性对照，不替换原结果，也不据此
调阈值。验证集按输入时长分位抽样；测试集错误案例用于排查，不估计发生率。
本检查不重新读取 BAM，无法独立确认 head 边界及真实 Poly 完整性。
