# 完整信号弱监督定位：独立可删除实验

本目录由用户明确指定：代码、选样清单、特征缓存、checkpoint、日志和结果全部
留在这里。它不修改 `src/holypoly`、Bonito、原 manifest、旧模型或旧结果。
`outputs/` 不提交 Git。不复制原始 POD5/BAM；选中 read 的完整信号仅在内存读取。

## 要回答的问题

没有 basecall 候选门槛、没有人工/弱边界输入时，构建级长度和有/无 Poly 标签
能否让一个小网络关注稳定的局部区域？本实验不能证明该区域的生物学身份。

* 原 manifest 的 train 每个长度 20 条，validation 每个长度 10 条；固定 SHA256
  排序选样，不用 test，不挑信号质量或原候选是否可用。不读取原定位字段。
* 完整原始信号按 12,000 samples 窗口、6,000 hop 扫描。只加载原始预训练
  Bonito v5，冻结 encoder/CRF，不使用历史联合 checkpoint。
* 重叠 encoder 特征按 raw-sample 位置平均，再每 8 个 timestep 平均为一个 bin。
  标准模型实测 stride 必须为 6，bin 最大 48 samples；记录末 bin 实际宽度。
* 缓存原 encoder 特征，训练一个独立二分类软 gate（Poly/背景）和全局正的
  samples→nt 系数：`length = rate × sum(gate × bin_width_samples / 48)`。
  不允许额外的全局长度旁路。仅 polyA 数据不能验证 polyT 或区分 A/T。
* 对照：同规模小 head 的 gate 不参与长度求和，长度由逐 bin 正强度求和，
  status 用其逐 bin logits 聚合；用于检查全局时长/信号能解释多少。
* 弱模型 loss：Huber(delta=10 nt) + 1×类别平衡 BCE + 0.02×gate 占用率
  + 0.1×相邻 gate 总变差。Huber 用 nt 尺度；不构造定位 targets。
  这些区域正则只是先验，不能保证真实定位、唯一解或少量中断定义。
* 固定训练轮数、不按 validation 选 epoch；默认三个种子。只报告相对构建
  标称弱标签的偏差、±10 nt 比例、0 nt 召回及 20 nt 误判。
* validation 各长度前 2 条额外做窗口平移稳定性，以及原始信号等宽遮挡。
  对比 gate 最强固定宽度窗口与三个不重叠随机窗口，均替换为标准化均值 0。
  遮挡会产生分布外信号，不能把长度下降直接当作准确定位证据。

## 执行

先设置外部输入变量，路径不内置于脚本：

```bash
export MANIFEST=<长度manifest.tsv>
export MODEL_DIR=<原始Bonito-v5模型目录>
export DATA_ROOT=<只读原始数据根目录>

# 默认仅预检：读 manifest/config、stat 选定 POD5，不加载信号或模型。
bash diagnostics/signal_weak_localization/run.sh

# 按批准的范围执行；明确选择一张 GPU。新目录拒绝覆盖。
GPU_ID=0 bash diagnostics/signal_weak_localization/run.sh --execute
```

可设置 `RUN_ID`、`TRAIN_PER_GROUP`、`VALIDATION_PER_GROUP`、`EPOCHS`、`SEEDS`。
真实执行前必须确认新增 loss 目标、信号读取规模和 GPU。默认上限 210 read、
800 万 samples；超限明确报错，不自动裁信号或丢弃 read。

执行脚本在真实运行后自动画图并检查固定时间率的容量限制。
已有本次实验的原始输出也可单独使用现有父环境画图，不再读取 POD5 或加载模型：

```bash
PYTHONDONTWRITEBYTECODE=1 \
.venv/bin/python diagnostics/signal_weak_localization/analyze.py \
  diagnostics/signal_weak_localization/outputs/<RUN_ID>
```

输出到该次运行的 `analysis/`，包含分组指标、跨种子位置一致性、遮挡配对表和
PNG/SVG/PDF。已有 `analysis/` 拒绝覆盖。最强 gate 遮挡天然针对模型敏感位置，
即使优于随机遮挡也只是依赖性证据，不是生物学 Poly 定位正确的证明。

```bash
mkdir -p diagnostics/signal_weak_localization/outputs/cache
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src \
src/bonito/.venv/bin/python -m pytest -q \
  -o cache_dir=diagnostics/signal_weak_localization/outputs/cache/pytest \
  --basetemp=diagnostics/signal_weak_localization/outputs/cache/pytest-tmp \
  diagnostics/signal_weak_localization/test_experiment.py
```

合成测试只检验算法和数据链路，不证明真实定位性能。真实运行完成后看
`REPORT.md`、`summary.json`、`predictions.tsv`、`occlusion.tsv`、`stability.tsv`。
`start_sample/end_sample` 仅为 gate>=0.5 的最长连续段，可能没有或分散；不宣称
完整 Poly 边界。`poly_is_complete=unknown`；无区间不自动等于 0 nt。

局限：小型同批构建数据、既有 manifest 的历史筛选偏倚、read 长度/接头捷径、
冻结 encoder 的上下文依赖、特征平滑、基于 gate 的尺度不确定性、validation 已
在此前诊断使用过。这个结果是开发诊断，不能作为独立测试或真实 cDNA 泛化结论。
