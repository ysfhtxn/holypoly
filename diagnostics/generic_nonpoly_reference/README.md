# 通用非 Poly 窗口时间参照验证

目标：检查不依赖已知 head/参考序列的时间参照，能否改善长度对构建标称弱标签的
一致性。本目录是独立诊断实验，不改生产网络、原 CRF、训练入口或任何历史结果。

**本次真实验证已完成：**
[最终报告和图](outputs/generic-nonpoly-dorado-20261109-074100-2/analysis/FINAL_REPORT.md)。
A/D/B/C 平均绝对标称偏差为 24.74/24.72/22.65/22.16 nt；有效参照覆盖率仅 52.69%，
未解决 0 nt 和 150 nt 问题。不是普通 cDNA 的独立准确率结论。

按用户本次明确要求，所有新输出、日志、真实 read 明细、中间表和缓存均保存在
本目录 `outputs/`；这是本次对默认外部 work root 输出规则的位置例外。
`outputs/` 已 Git 忽略。不要把原始 BAM/POD5、完整序列或模型权重复制到这里。
不要提交真实 read ID、机器路径、实验明细或缓存。本目录可由用户整体清理。

## 目录和当前状态

```text
diagnostics/generic_nonpoly_reference/
├── README.md
├── PLAN.md
├── window_config.json            # 固定窗口和质量规则
├── generic_windows.py            # 不接收标签/head/参考比对的提取接口
├── prepare.py                    # 默认预检；显式扫描才读 BAM records
├── regression.py                 # 本地小型 Huber 样条，不依赖旧诊断代码
├── fit.py                        # A/B/C/D、配对 read-bootstrap、组内打乱
├── analyze_results.py            # 可用性分层、五组 train 子集敏感性
├── plot_results.py               # Python 总览图，PNG/SVG/PDF
├── common.py                     # 输入隔离、输出边界和版本记录
├── run.sh                        # 预检或提取→拟合→Markdown 报告
├── test_generic_reference.py     # synthetic 单元检查
├── smoke_synthetic_pipeline.py   # synthetic BAM 端到端检查
└── outputs/                      # 全部生成物，不进 Git
    └── <运行名>/
        ├── logs/
        ├── cache/
        └── analysis/
            ├── plan.json
            ├── cohort.tsv
            ├── features.tsv
            ├── window_metrics.tsv
            ├── coverage.tsv
            ├── scan_summary.json
            └── fit-seed-20260923/
                ├── REPORT.md
                ├── summary.json
                ├── predictions.tsv
                ├── by_length.tsv
                └── within_group_shuffle.tsv
```

当前完成真实提取、拟合、分析和图表；进度见 `PLAN.md`，23 项 synthetic 单元检查通过。
默认预检只生成 plan/cohort，不产生 features 或模型结果。当前入口生成表格和
Markdown 报告；`run.sh` 不自动画图，后续分析和图表按下面命令执行，仍须放在本目录。

## 固定实验设计

首先复用上次 1,400 train、3,441 validation 的固定 read 清单、标称弱标签与候选
时长。输入旧 `features.tsv` 时仅保留四列：read_id、split、nominal_length_nt、
candidate_samples；丢弃全部旧 head 特征和构建身份。禁止包含 test 或重复 read。
这保证只改变参照来源，不把候选边界变化混入比较。

提取只使用 basecall 序列、Q、moves、trim 和 raw sample 总数，不使用参考基因组、
构建名、标称长度、已知 head 坐标或 BAM MAPQ。因而支持未比对的 Bonito BAM。
basecaller 必须输出 mv/ts/ns；同一轮比较使用同一来源，并记录 source-name。
旧 Dorado 结果可以验证方向，但部署到 Bonito 前还需复核，不能默认等价。

沿用现有末端 A/T 候选规则（默认 10 个目标碱基、允许连续中断 2、比例 0.8、
末端距离 100 bases）。这只是候选规则，不修改生物学标签、0 nt 或坐标定义。
候选唯一时，向 read 内侧隔开 24 bases，固定取四个相邻且互不重叠的 96 bp 窗口。
两个末端和 A/T 对称处理，不按构建身份选边。窗口失败不搜索替代位置。

窗口默认平均 Q≥15、最大同聚物≤6 bases、单一碱基比例≤0.7、熵≥1.2 bits，
不含 N；moves 共享边界块或映射异常也拒绝。规则在扫描前固定，记录配置哈希。
这些是窗口质量规则，不是重新定义 Poly。至少两个有效窗口才给时长率中位数和
log-rate 离散度。没有候选、多候选、缺 moves、无有效窗口、read 未找到等均保留
原 read、记录原因和缺失，绝不直接改为 0 nt。

| 对照 | 输入 |
|---|---|
| A | 固定原候选时长 |
| D | A + 窗口可用数、平均质量、尝试数、参照可用性，不提供时间率 |
| B | D + 通用 samples/base 和窗口间时间率离散度 |
| C | B + 候选时长/通用时间率 |

使用上次相同类型的小型 Huber 样条回归，delta=10 nt、ridge=0.01。
填补、标准化、结点仅在 train 学习；输出仅下限裁到 0，不限定上限。
四组参数量不同，完整参数记录于 summary；不是容量匹配或神经网络对照。

50 次打乱：在 validation 同标称组、同有效窗口数/可用性和固定 Q 分箱内，将
时间率与离散度整体置换，保持候选时长与质量特征不变，并重算比值。报告小分层
中不能充分打乱的 read 数。标称标签仅用于此人工控制的分层，不参与正常提取。
1,000 次按标称组的配对 read-bootstrap，同时报告相对 A 和 D 的偏差改善区间。
固定 seed=20260923。更换拟合 seed 仅更换 bootstrap/shuffle，**不证明 train 抽样稳定性**。

## 运行

使用已有两个环境，不安装依赖。执行脚本时工作目录应为项目根目录。

```bash
COHORT=diagnostics/length_boundary_duration/outputs/step3_feature_ablation/features.tsv
BAM="${HOLYPOLY_DATA_ROOT}/dorado_calls/poly2p5per/dorado_basecalls.bam"

# 仅预检：读取小 cohort 表、stat BAM，不读取 BAM records、不拟合。
bash diagnostics/generic_nonpoly_reference/run.sh \
  "$COHORT" "$BAM" dorado-existing-fixed-length
```

这里 `HOLYPOLY_DATA_ROOT` 应指向包含 `dorado_calls/` 的定长原始数据根目录；也可
直接把 BAM 变量改成显式输入路径。路径缺失会报错，不自动改用别的数据。

```bash
# 获得扫描授权后：一次只读 BAM 扫描，再做小型 CPU 拟合。
# 使用新 RUN_ID；已有目录拒绝覆盖。
RUN_ID="generic-nonpoly-dorado-$(date +%Y%m%d-%H%M%S)-$$" \
bash diagnostics/generic_nonpoly_reference/run.sh \
  "$COHORT" "$BAM" dorado-existing-fixed-length --scan-bam
```

扫描预计读取整个指定 BAM（当前历史输入约 3.12 GiB），为 4,841 个固定 read
提取元数据。预计 CPU 1–5 分钟、输出约 5–20 MiB，受磁盘速度影响；无 GPU、
无 POD5 读取、无神经网络训练或 checkpoint 加载。执行前以 plan 中的实际字节数
为准。若原 BAM 未索引，选择少量 read 也仍需顺序扫描；默认不自动建索引。

脚本可配置 `RUN_ID`、`WINDOW_CONFIG`、`ANALYSIS_PYTHON`、`BONITO_PYTHON`、`SEED`。
所有输出目录都必须留在本诊断 `outputs/` 内，拒绝符号链接逃逸和已有运行目录。
比较配置时另建实验，不在已有 validation 上反复挑规则后宣称独立性能。

已完成拟合的运行，可从提取表继续分析、画图，不再扫描 BAM：

```bash
ANALYSIS=diagnostics/generic_nonpoly_reference/outputs/<运行名>/analysis
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
.venv/bin/python diagnostics/generic_nonpoly_reference/analyze_results.py \
  --audit-dir "$ANALYSIS"
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python diagnostics/generic_nonpoly_reference/plot_results.py \
  --audit-dir "$ANALYSIS"
```

分析目录和图目录已有则拒绝覆盖；只重画时可加 `--figures-name figures_v2` 等新名字。
敏感性使用原 1,400 train 中每组 150 条的五组重叠子集；不是新增全规模 train 抽样。

## 检查与解读

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -m pytest -q \
  -o cache_dir=diagnostics/generic_nonpoly_reference/outputs/cache/pytest \
  --basetemp=diagnostics/generic_nonpoly_reference/outputs/cache/pytest_tmp_manual \
  diagnostics/generic_nonpoly_reference/test_generic_reference.py

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src OPENBLAS_NUM_THREADS=1 \
src/bonito/.venv/bin/python \
  diagnostics/generic_nonpoly_reference/smoke_synthetic_pipeline.py
```

先看 coverage：各组可用率、缺失原因、两方向覆盖，不能只统计成功提取者。
再看 C 是否优于 A **和 D**、配对打乱是否使结果变差，分组检查 0/20/60/80/150 nt。
均值倒置、长组低估、±10 nt 内比例都要看，不能只选整体最好看的指标。
没有定位标签，不能用这一实验声称边界准确度改善。

限制：固定 cohort 历史上按 head 可用性选过，且来自合成构建，不能代表任意
cDNA；虽然提取不使用 head 身份，选出的普通窗口在本数据中仍可能落在构建 head。
当前保留旧候选时长，尚未评价通用候选的端到端召回或漏检率。下一阶段应固定
规则后检验更多 train 抽样、实际 cDNA 覆盖率和未参与调参的数据/新批次。
所有偏差均相对标称弱标签，不是独立逐 read 真值或正式准确率；不承诺复现 22% 改善。
