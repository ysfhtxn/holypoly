# 以证据分级、排除 head 的数据集制作试验

本次按用户要求，代码和所有输出统一放在项目根目录的本目录；这是本次实验对默认外部 work root 输出规则的明确例外。原始 BAM/POD5/参考保持外部只读，不复制进仓库。本目录 `.gitignore` 忽略 `outputs/`，真实 read 信息、元数据注册表、日志与快照不可提交。

## 流程

```text
小文件预检、参考结构审计、输入指纹及历史 split 清单
  ↓
完整顺序扫描每个来源的 Bonito + Dorado 元数据 → SQLite 全 read 注册表
  ↓
构建归属一致 + 基本元数据合格 → 全局 UUID 哈希分层抽样
（来源 × 标称长度 × 方向，每层 train/validation 各约 10 条；不访问 test 信号）
  ↓
仅访问抽中 UUID 的 POD5 → head 末端 anchor/moves 审核 → raw-edge 候选
  ↓
pA 尖峰、数值饱和、漂移、台阶、疑似非目标后缀及 supplementary 审计
  ↓
主弱标签池 / 风险挑战池 / >12000 samples 长候选池 / 技术失败池
  ↓
长度 manifest + 不重叠的 head 内部序列 manifest + 分层覆盖与审阅页面
  ↓
人工边界/接头/截断复核 → 独立长度与批次验证 → 再决定扩容和训练
```

**当前只完成获准规模的小试**：全量元数据扫描，不等于全量原始信号 QC。约 560 条原始信号的抽样上限由来源数、参考构建数与每层数量决定。顺序读取约 7.72 GiB BAM，CPU 单进程；元数据建表、导表和审计输出预计约 0.5–2 GB（实际随记录数变化）。不加载模型、不用 GPU、不训练。扩大信号访问范围须再次报告规模并取得授权。

## 数据定义与约束

- `nominal_length_nt` 和 `training_length_nt` 为构建级弱标签。兼容消费代码的 `true_length_nt` 复制同一弱标签，不代表逐 read 真值。
- 边界来自 Dorado head 对齐及 move table，仅为 provisional。Poly 端点和完整性留空，不监督 location，不把 raw-edge 候选当作纯 Poly。
- 两个方向都在**编码器之前**截取 head 以外真实区间；不反转电流。消费代码将区间左对齐并右侧补零到 12000 samples，padding mask 标记补齐区域。
- 0 nt 按 forward/reverse 分层，作为合法弱负标签；技术失败另列。
- 超过 12000 的候选保留完整坐标，不截短后赋予完整标称长度，不进入当前长度训练视图。
- 不按低方差删除 Poly。尖峰、漂移和疑似非目标是启发式风险证据，不直接宣称接头或坏信号。
- head 序列窗口独立，用参考内部精确、唯一、质量合格片段；不生成标称长度重复 A/T 序列作为真值。配套 manifest 继承 UUID、split、源长度 manifest SHA256。
- 现有历史 split 一致则继承；历史 train/validation/test 冲突隔离。这里只覆盖 settings 中显式列出的历史 manifest，不能据此断言任何旧 checkpoint 都无泄漏。
- 全局 bottom-k 哈希抽样在**基本元数据合格集合**中执行，抽样后再做末端 anchor 与信号 QC。后续失败保持可见，不补样掩盖失败。抽样采用 train/validation 等额，不能将未经加权的总体比例当作原始数据通过率。
- `main_weak` 只表示当前自动筛选通过，不表示“人工可信”或已证明高信噪比。`review_template.tsv` 初始为空，可信/存疑/无法判断比例仍待人工审阅。
- 时长参考关闭；仅有 train 拟合的时长对照，和 validation 对标称值的描述性偏差。来源不自动等同测序批次。
- 七种 head 与长度一一对应；150 nt head 的末端设计差异未确认。排除 head 不保证消除候选接头、来源和切割过程的捷径。缺乏独立测量，不能正式声称长度准确率或泛化能力。

## 运行

使用现有 `configs/local.yaml` 或环境变量 `HOLYPOLY_DATA_ROOT`、`HOLYPOLY_WORK_ROOT` 定位只读数据和历史 manifest。输入相对路径、抽样数量和技术阈值在 `settings.json`、`inspect_signals.py` 中集中记录；它们均进入快照。依赖沿用 Bonito 独立环境，不新增依赖。

仅预检，不扫描 BAM/POD5，不创建运行输出：

```bash
bash dataset_preparation_trial/run.sh \
  --output-dir dataset_preparation_trial/outputs/new-pilot --dry-run
```

新建一次完整小试（会读取 settings 指定来源的全量元数据，**不是全量信号制作**）：

```bash
bash dataset_preparation_trial/run.sh \
  --output-dir dataset_preparation_trial/outputs/new-pilot --run
```

已完成 catalog 时按阶段继续，避免重新扫描 BAM：

```bash
bash dataset_preparation_trial/run.sh \
  --output-dir dataset_preparation_trial/outputs/full-metadata-pilot --stage signals --run
bash dataset_preparation_trial/run.sh \
  --output-dir dataset_preparation_trial/outputs/full-metadata-pilot --stage export --run
```

每个阶段只写一次，不覆盖旧证据。中途异常会保存失败记录；不支持对部分损坏阶段静默续跑。新尝试必须另建目录。`--max-records` 可做前缀技术验证，但该模式不代表全量随机抽样。

输出入口：`outputs/full-metadata-pilot/REPORT.md` 与 `review.html`。`catalog.sqlite` 和 `split_registry.tsv` 保存完整状态；未抽中者为 `not_audited`。主 manifest 没有 test 信号、不是正式训练/测试认证数据。均衡视图若有缺层可能为空，见 `coverage.tsv`，不偷偷丢组伪装均衡。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:dataset_preparation_trial CUDA_VISIBLE_DEVICES='' \
  src/bonito/.venv/bin/python -B -m pytest -q \
  dataset_preparation_trial/test_workflow.py -p no:cacheprovider \
  --basetemp=dataset_preparation_trial/outputs/cache/new-pytest
RUFF_CACHE_DIR=dataset_preparation_trial/outputs/cache/ruff \
  .venv/bin/ruff check dataset_preparation_trial/*.py
```

合成 BAM + mock POD5 完整链路测试验证：全量元数据/有限抽样、历史冲突、双向 0 nt、head/move 共享块拒绝、低方差保留、NaN 拒绝、超长不截短、路径限制、配套序列 SHA/非重叠，以及原消费代码的右 padding 与 mask。真实数据运行只证明链路和审计可执行，不能代替科学验证。

完成后可复核 manifest、配套序列、UUID 和输入指纹：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:dataset_preparation_trial CUDA_VISIBLE_DEVICES='' \
  src/bonito/.venv/bin/python -B dataset_preparation_trial/verify_outputs.py \
  dataset_preparation_trial/outputs/full-metadata-pilot --report
```
