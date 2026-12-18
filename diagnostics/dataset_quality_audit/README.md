# 分层数据集质量与捷径审计

[本轮结论与建议](outputs/stratified-20261113/interpretation/FINDINGS.md) ·
[详细判读后报告](outputs/stratified-20261113/visual-review/REPORT.md) ·
[全部560条波形复核画廊](outputs/stratified-20261113/analysis/review.html) ·
[28页总览复核记录](outputs/stratified-20261113/contact-sheets/REVIEW.md) ·
[原始提取与只读核对](outputs/stratified-20261113/extraction_summary.json)

所有代码、审计明细、图、日志、测试临时文件和缓存放在本目录。根 `.gitignore`
整体忽略 `diagnostics/`；不复制原始 POD5/BAM，不修改正式 manifest、模型或标签。
原5个诊断目录的迁移清单见 `outputs/migration.json`，历史产物未改写。

## 三项工作与证据边界

1. 按 cohort×标称长度×Poly类型分层，0 nt 区分方向，每层原 train/validation
   各均匀抽10条（固定seed），共20条。不使用test，不挑信号好坏或模型误差。
   这是审计配额设计，汇总比例不能直接当作全数据集80/10/10总体发生率。
2. 校准原始int16为pA；保留完整read、head边界和候选三个显示轮廓，记录电流
   分位数、相邻大跳变、分块电流变化、首尾差和ADC数值极限。**低方差不拒绝**。
   阈值是固定的技术启发式；漂移或跳变也可能是真实分子内容，不能直接认定接头。
3. 比较标称长度、同一Dorado观察到的最长连续A和已有pt标签（如有），分开标源。
   用户已确认没有独立长度测量，`independent_length_status=not_available`。
   源BAM可重现head边界不代表独立验证。小型CPU回归对照只在主cohort的train拟合，
   用validation比较时长、来源、raw-edge代理及其组合，排除跨cohort训练read重叠。
   按POD5 acquisition ID核查是否独立run；不把cohort目录名当批次证据。

自动审计有风险记“存疑”；无风险或证据不足记“无法判断”，不自动认证“可信”。
人工复核可以判断**信号适用性**，仍不能仅凭形态证明真实长度或Poly完整性。
自动/人工归因、复核覆盖率和三类比例单列，不把未复核当作已通过。

本轮已完成560条波形总览（28层×20条）及12条详细暂定判读，复核者为Codex。
总览覆盖不等于逐read边界或真值认证。自动为93条存疑/467条无法判断，
叠加12条详细判读后为92条存疑/468条无法判断，均无足够证据认证“可信”。

## 运行

从项目根目录运行，不带 `--run` 只读预检（读取已声明manifest/stat，不打开BAM/POD5）：

```bash
bash diagnostics/dataset_quality_audit/run.sh \
  --config configs/local.yaml \
  --cohort current metadata/<length-dataset>/manifest.tsv \
  --cohort other_run metadata/<other-dataset>/manifest.tsv \
  --reference fixed_len_ref.fa \
  --per-group 20 --seed 20260923 \
  --output-dir diagnostics/dataset_quality_audit/outputs/<new-run>
```

预检报告固定UUID数、实际配额、BAM遍数/字节、预计信号读取量和资源。
加 `--run` 才提取。各源BAM顺序扫描一次，检查所有选中read的重复primary与补充比对；
只按固定UUID读取POD5。默认不自动建索引、全扫POD5或加载模型/GPU。
相对manifest在work root下；BAM/POD5须在data root下；输出只能在本实验outputs内。
`--thresholds <json>`可显式覆盖 `audit.DEFAULTS`，新规则须新建运行，不回填旧结果。

提取完成后仅使用本地表格分析，不再打开外部数据：

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
.venv/bin/python -B diagnostics/dataset_quality_audit/analyze.py \
  --run-dir diagnostics/dataset_quality_audit/outputs/<run> \
  --primary-cohort current
```

分析生成固定的ridge=0.01回归：训练集学习填补/标准化，未知source回退到train均值。
全manifest元数据基线与同一信号抽样子集的对照分开报告；各自用相同read比较。
raw-edge代理是原始边缘64samples电流中位数及末端32个叫出碱基GC比例，
不是已确认的接头。该探针能发现可用线索，不能证明生产网络实际使用此线索。

`summarize.py --run-dir <run>`从本地表格生成风险汇总图和12条示例；
`contact_sheets.py --run-dir <run>`生成全部分层三视图总览。两者都不访问外部数据，
输出目录已存在时拒绝覆盖，示例选择不用于估计风险比例。

## 复核与重新汇总

打开 `analysis/review.html`，先看图，再展开来源与自动证据。绿色为原候选，
橙色为provisional head边界；点击导出TSV，保存到本次outputs内的新文件名，
不要覆盖首次未复核的模板。浏览器不会自动保存或上传数据。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src .venv/bin/python -B \
  diagnostics/dataset_quality_audit/analyze.py \
  --run-dir diagnostics/dataset_quality_audit/outputs/<run> \
  --primary-cohort current \
  --annotations diagnostics/dataset_quality_audit/outputs/<run>/reviewed.tsv \
  --report-name reviewed-analysis --no-gallery
```

人工三分类必须填写复核人。现有代码不会把表中手填长度自动升级为独立真值；
若将来取得独立测量，需要记录方法、逐read对应及原始证据，另行验证。

## 检查

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src CUDA_VISIBLE_DEVICES='' \
src/bonito/.venv/bin/python -B -m pytest -q \
  diagnostics/dataset_quality_audit/test_audit.py -p no:cacheprovider \
  --basetemp=diagnostics/dataset_quality_audit/outputs/cache/pytest
```

本轮真实输入和运行参数在 `outputs/run_arguments.json`，实际资源在 `outputs/preflight.json`。
源码快照以 `.py.txt` 保存于运行的 `code_snapshot/`，SHA256与提取plan一致。
首次报告渲染失败的本地表保留在 `analysis-incomplete-first-attempt/`，由完整的
`analysis/`取代；未因此重复扫描外部数据。
