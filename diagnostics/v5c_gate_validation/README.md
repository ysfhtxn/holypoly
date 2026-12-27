# V5-C 第八阶段 · 判零验证和长度梯度

入口为 `diagnostics/v5c_gate_validation/run.sh`，使用第七阶段
`all --full-validation` 的完整归档。仅分析 validation。C2 和 C5 的标称训练上限
分别为 150、100 nt。两者都使用各自学到的全局 α，β 为 0，无退出偏置。
不更新模型、不改训练配置、损失或生产解码。所有标称值均来自构建弱标签。

## 运行

同步本目录和原有诊断代码，保留外部第七阶段归档及其上游结果、信号缓存和可信
checkpoint。配置本机 `configs/local.yaml` 或导出 `HOLYPOLY_WORK_ROOT`
和 `HOLYPOLY_DATA_ROOT`。从仓库根目录执行，选择一张物理 GPU。

```bash
export GPU_ID=0
diag=diagnostics/v5c_gate_validation/run.sh
src=readout-20261227T065541Z
name="validation-$(date -u +%Y%m%dT%H%M%SZ)"
size=(--full-validation)
echo "$name"

bash "$diag" all --source "$src" --name "$name" "${size[@]}" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" "${size[@]}" --run
```

预检只读取归档表和文件属性。运行需要 Bonito 子项目的独立环境。
默认快速版把上面的 `size=(--full-validation)` 改成 `size=()`。
任一步骤失败时，后续命令会停止。每次写入都需要新的名字。

| 规模 | P0/P2 评估 | P1/P3 自然信号 | P4 归档长信号 | P5 每模型求梯度 | 不重复缓存 read | 估计耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 小样本 | 28 | 56 | 16 | 6 | 61 | 1–3 分钟 |
| 快速 | 448 | 896 | 64 | 40 | 932 | 2–6 分钟 |
| 完整验证 | 3,497 | 6,996 | 64 | 160 | 6,996 | 5–15 分钟 |

数量来自本次归档的预检。耗时按之前 RTX 3090 的回放速度和此次计算量估计。
每次 GPU 运行访问约 3,405 MiB 的缓存文件和 687 MiB 的模型文件，含校验和寻址
预计逻辑读取约 5–9 GiB。建议单张 24 GiB GPU、16 GiB 主机内存和每次 1 GiB
外部可用空间。小样本也要校验其涉及的整份缓存文件。
不读取原始 POD5，不加载训练 manifest，不评估 test。

若要拆开排查，可以分 CPU 归档分析和单卡回放两组，或将组名改为
`p0` 至 `p5` 任意一项。跑过 `all` 无需重复。

```bash
bash "$diag" cpu --source "$src" --name "$name-cpu" --full-validation --run
bash "$diag" gpu --source "$src" --name "$name-gpu" --full-validation --run
bash "$diag" p5 --source "$src" --name "$name-p5" --full-validation --run
```

## 结果与判读

结果目录为 `<work_root>/<results_dir>/v5c_gate_validation/<name>/`。
先检查 `complete.json`、`plan.json` 和各项 `pN_summary.tsv`。
若异常中断，检查终端和 `failure.json`。预检失败不创建输出。
所有逐 read 表和向量仅写入外部工作目录。

### P0 · 零判定和原回归组合（CPU）

从第七阶段 P3 恢复固定评估侧的原判定。比较连续回归、原共享状态、MAD、
负平台覆盖率、Conv 和 Transformer 第 1 层。后两种早期向量的判定也沿用
第七阶段全量校准结果，快速和小样本仅缩小评估范围。判零输出 0 nt，判存在
则输出原回归，原模型 failure 保留为缺失。偏差按有输出的 read 计算，容差命中
以全部评估 read 为分母。检查 `zero_hit_gain`、`positive_hit_gain`、
`positive_within_10` 和 `p0_by_length.tsv`，区分零组收益和正组损伤。

### P1 · 整文件留出（GPU）

校验 C2、C5 的 Conv 和第一层 Transformer 状态一致，并比较首批输出。
只重提一次有效 token 平均向量，保存在 `early_features.npz`。每次留出一个
POD5 文件，其余文件拟合两类质心投影和阈值，每条 read 只参与一次留出计分。
阈值最大化零、非零两组状态一致率的等权平均。`p1_by_file.tsv` 分文件报告，
`p1_errors.tsv` 保留误判，`p1_length.tsv` 汇总全部留出预测与原长度的组合。
这里检验判零器跨文件的稳定性。原 C2/C5 模型训练时可能见过相同文件的其他
read，不能据此声称整个模型在独立批次上的泛化能力。

### P2 · 困难负样本、短 Poly 和 Tier 3（CPU）

审计第七阶段评估侧的 `hard_negative`、20/40 nt、Tier 3 和交集，保留
`p2_hard_negatives.tsv`、`p2_errors.tsv` 和 `p2_by_length_tier.tsv`。
子组可以重叠，不能相加。单一类别子组的平衡一致率留空。failure 单列。

### P3 · 四特征联合及消融（GPU，与 P1 共享）

比较四个单特征、信号二项、编码器二项、全部四项和四个去一项组合。
各特征统一为分数越高越倾向判零。组合使用校准侧均值和标准差归一化，再等权平均，
常量特征标准分置零。分别报告第七阶段固定划分和逐文件留出。两种协议各自重新
拟合方向、标准化参数和阈值，不在评估侧调参。小样本或快速版使用对应子集校准。
完整验证的 `projection_check.tsv` 对照第七阶段的投影、阈值和判定漂移。

### P4 · 末端对齐和有效积分窗口（CPU）

第五阶段有 200–500 帧、间隔 10 帧的完整编辑响应。实际有效帧数 T 为目标值
或目标值减 1。C2 的模板帧数 x 为 T，观测 y 为 Gate 和。C5 对应
`x = 2 × floor(T/2)`、`y = 2 × sum(Gate)`，保留其奇偶模板。
用 200、220、…、500 档最小化 `(min(x,W) − y)²`，搜索 1–500 帧的共同 W
和每条 read 的 W。在 210、230、…、490 档比较模型实际输出和三种近似的
绝对差。每条 read 的比例沿用原模型 α 和 s_local。留出的是编辑档位，同一
read 的其他档位参与拟合。拟合宽度仅描述这组编辑响应。

`p4_by_end.tsv` 使用第七阶段 400→500 帧的保留段，以距末帧 20 帧分箱并区分
奇偶。插入的 100 帧不在该表，不能按零填充。起点或末端对齐可能比较不同内容。
`end_better_n` 统计末端对齐的 Gate 平均绝对差更小的 read 数。合成编辑无法
验证真实 >150 nt 的预测能力。

### P5 · 冻结终点的长度损失梯度（GPU）

完整验证每模型使用第七阶段的 64 对零/非零等时长样本，加上评估侧独立抽出的
20、150 nt 各 16 条原始样本。只对未编辑输入按原标称训练目标求导。
`above_training_cap` 标明超过该模型训练上限的样本。使用 eval 模式，沿用
第七阶段归档的前向批量大小（本次为 16），避免单条前向改变数值计算路径。
末批不足时用末条输入填充，填充行不计分。对每条选中的 read 分别计算原
`PolyAuxiliaryLoss` 中的加权 Huber 长度项，δ 为 10 nt。每次只对一条
read 调用 `autograd.grad`，检查同批其他行的激活梯度为零。无批均值缩放，
不使用优化器，不累积或更新参数。长度和 Gate 总和回放容差分别为
0.01 nt 和 0.01 帧，共享状态必须一致。

如果正式运行在 P5 中断，可使用独立的 `p5` 命令写入新目录。原目录保留
失败记录，P5 单项的完成记录只覆盖本次重跑的 P5。

`p5_reads.tsv` 含长度输出导数、Gate logit 梯度、长度 TCN 末块和末层
Transformer 输出的梯度范数，以及 Gate 投影、长度 TCN、末层 Transformer
参数梯度范数和 log α 的有符号导数。检查原始预测、Gate 和、共享状态、
padding 及链式法则。先比较 `median_abs_d_loss_d_nt` 和
`median_gate_grad_l2`，再看 `median_transformer_param_l2` 与
`median_log_alpha_param_l2`。参数组维度不同，范数不能直接解释为相对贡献。
结果仅代表当前终点的局部长度梯度，未加入 status 或 basecalling 损失。

