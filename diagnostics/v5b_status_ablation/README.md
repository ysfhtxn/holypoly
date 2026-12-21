# V5-B 有效帧数、状态梯度与监督分支对照

本目录使用单独的启动器和外部输出目录。依赖同一版本仓库下的
`v5b_status_recovery`、`v5b_status_diagnostic`、`v5b_d1`、门控和网络诊断工具。
原始数据、旧训练权重、旧实验缓存和默认训练入口保持不变。

## 启动

在仓库根目录执行。在当前 shell 下设置好
`HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT` 和 `HOLYPOLY_POD5_ROOT`。
沿用之前训练的挂载布局，目录内部相对路径不变。也可使用正确配置的
`configs/local.yaml`，此时将下面两处配置参数改为该文件。

```bash
export GPU_ID=1
diag=diagnostics/v5b_status_ablation/run.sh
source_run=status-20261221T091949Z-p2
name="ablation-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"
bash "$diag" all --config configs/default.yaml --source "$source_run" --name "$name" --dry-run
bash "$diag" all --config configs/default.yaml --source "$source_run" --name "$name" --run
```

用 `p0`、`p1`、`p2`、`p3`、`p4` 替代 `all` 可单独执行，每次正式执行使用新名称。
默认只预检。P0 预检还会复算已归档的三张验证表。GPU 阶段预检只核对配置、
元数据、验证顺序和文件是否存在。正式运行再校验模型、清单、抽样顺序和缓存。
P0 可以单独在 CPU 执行。其余任务串行使用所选的同一张显卡。

需要外部 `results/v5b_status_recovery/<source_run>` 及原 C5 的配套归档。
P4 还需要对应 C pilot 的 `run_summary.json`。默认复用 `cache/<source_run>`
的 6 个已校验信号文件，首轮抽样额外需要的 ID 从 POD5 补读。若旧缓存未同步，
在两条命令都加 `--signals pod5`，将为选定阶段在新目录采集信号。
不读取 test 信号，不自动选择阈值、替换正式权重或改变数据标签。

按已有 RTX 3090 的耗时估算，全套约 7–12 小时，共享盘速度会影响耗时。
复用约 3.05 GiB float32 信号缓存，另有少量首轮信号、元数据和模型文件。
P1 和 P2 各加载约 3.7 GiB 检查点，另有校验与训练加载。
默认五组训练共产生约 3.4 GiB 权重和约 0.2 GiB 表格，建议预留 10 GiB
外部磁盘空间和 16 GiB 主机内存。若重建信号，建议预留 14 GiB 磁盘。
`--steps 256` 可将 P3 和 P4 限制在各自前 256 步，P1 和 P2 的权重集合不变。

## 结果与解释

输出为工作目录下 `results/v5b_status_ablation/<name>/`，每阶段有独立
`complete.json`，整套成功时顶层也有 `complete.json`。未完成时先看
`failure.json`，保留已完成的结果。脚本不覆盖已存在的运行目录。

| 阶段 | 实验 | 重点文件 |
| --- | --- | --- |
| P0 | 对 C5 和第 6 轮两组终点比较有效帧数、状态判零及固定偏置替代 | `frames.tsv`、`bias.tsv` |
| P1 | 回放 C5 和每组第 256、1024、2048、3072、3500 步，核对起点和终点的原始预测 | `summary.tsv`、`paired.tsv`、`replay.tsv` |
| P2 | 对同一批 11 份权重，在固定训练批次上分解状态梯度 | `conflicts.tsv`、`batches.json`、各模型 `batches.tsv` |
| P3 | 两组均恢复 C5、AdamW 和随机状态，按第 6 轮顺序训练 Sum + Shared 与 Sum + Location-only | `summary.tsv`、`branches.tsv`、`checks.json` |
| P4 | 从 Bonito v5 预训练权重、新初始化的 Poly heads 和新 AdamW 开始，训练第一轮，增加 Mean + Shared 组 | 同 P3，另见各组 `training.json` |

- P0 的判零分数为零类与存在类的 logit 差，Spearman 相关同时按标称长度、
  标称长度与文件分层。默认分箱边界为 40、72、100、200 帧，右端点计入，
  可用 `--frame-edges` 修改。72 源于上轮观察，不能据此推断因果或制定阈值。
- P1、P3、P4 使用 6,996 条相同顺序的长度验证和 224 条参考 head。
  `paired.tsv` 分标称长度记录进入和退出 ±10 nt 的数量。正长度组等权，
  全体按 read 等权，保留 failure。标称长度是构建弱标签，不能代表逐 read 真值。
  P1 保留超过 0.01 nt 的回放记录。若状态或容差分组改变，串行运行会停止供复核。
- P2 固定种子从第 6 轮选取 16 个配对训练批次，可用 `--gradient-batches`
  修改。模型为 eval 模式，开启梯度，不更新参数。对同一个共享 CE 残差分别
  求经 Location 和 Length logits 回传的梯度。两路相加得到状态梯度。
  报告加权后、裁剪前的范数和余弦，另含配套参考 head 原生 CRF 梯度。
  负余弦比例仅以两路范数均非零的批次为分母，无连接与零梯度分别记录。
  该分析不模拟 AdamW 的实际更新方向。
- P3、P4 默认每组 3,500 步，在 256 和终点完整验证并保存权重。
  三项 loss 系数沿用原配置 1/1/0.1。Shared 使用两路状态 logits 均值的 CE。
  Location-only 使用 Location 的 read 级状态 CE，保持长度积分与参考 head
  训练，校验 Length 状态分类器没有梯度或参数变化。无逐帧位置监督。
  `active_status` 表示当前策略，`shared_status` 保留原融合结果供诊断。
  P4 检查初始参数摘要和首轮顺序是否匹配原 C pilot，所有新增权重仅供诊断。
  单轮结果只能比较早期行为。

## 合成测试

```bash
PYTHONPATH=.:src:src/bonito:diagnostics/v5b_gate_diagnostic:diagnostics/v5b_status_diagnostic:diagnostics/v5b_network_diagnostic:diagnostics/v5b_status_recovery \
src/bonito/.venv/bin/python -B -m pytest -p no:cacheprovider -q \
  diagnostics/v5b_status_ablation diagnostics/v5b_status_recovery \
  diagnostics/v5b_status_diagnostic diagnostics/v5b_network_diagnostic
```
