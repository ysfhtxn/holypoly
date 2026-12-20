# V5-B 网络内部诊断

复用[门控回放](../v5b_gate_diagnostic/README.md)的完整验证结果。比较 A1–A3、C1–C3 和旧 E15。模型保持 `eval()`，不创建优化器，不更新参数，不读取 test 信号。这里只检查构建标称弱标签下的现象，定向抽样的比例不能外推到整个数据集。

## 运行

从仓库根目录执行。默认使用 `configs/local.yaml`，换机器时参照门控回放配置工作目录、数据目录和 POD5 根目录。另需旧 E15 checkpoint 和配套的序列 manifest。只使用可信的本地模型文件。

```bash
diag=diagnostics/v5b_network_diagnostic
bash "$diag/run.sh" --dry-run
GPU_ID=0 bash "$diag/run.sh" --run
```

预检只读已有验证表、归档和文件元数据。默认使用 `full-20260923-20261219T074142Z`，通过 `--gate-run` 指定同一组模型的其他完整回放目录名。两条命令均可设置 `--per-group`，默认为 16，范围 1–100，匹配不足时中止。每次结果写入工作目录下的 `results/v5b_network_diagnostic/probe-<UTC>/`，也可用 `--name` 指定新名称。

## 如何读结果

“常见向量”指 C2 验证集长度分支的三个状态 logits 中出现频次最高的完整向量，按浮点值精确匹配。组内不重复，G1–G3 为一套配对，G4–G5 为另一套。每套按同标称长度、同 POD5 文件匹配，优先选择局部速度和有效帧数接近的对照。长度阈值均使用原始回归值。

| 组 | 选择条件 |
|---|---|
| G1 | 标称正样本，C2 距标称值 ≤10 nt，C2 >10 nt 且 C3 ≤10 nt，C2 为常见向量 |
| G2 | 标称正样本，C2 和 C3 均 >10 nt 且距标称值 ≤10 nt，C2 为常见向量 |
| G3 | 与 G2 的长度条件相同，C2 为其他向量 |
| G4 | 标称 0 nt，C2 >10 nt 且 C3 ≤10 nt |
| G5 | 标称 0 nt，A3 状态为 zero_nt 且回归值 >10 nt，排除 G4 条件 |

- `reads.tsv` 记录每条读段的 TCN 特征、状态分类器、Gate 和 Rate。只统计有效帧。`gelu_all_zero` 表示长度分支分类器的 GELU 输出全为零，`bias_only` 表示该分支状态 logits 精确等于末层偏置。融合后的状态还取决于另一个分支。`mean_pool_bias_distance` 仅将池化和除以有效帧数，单独重算该分类器到偏置的距离。饱和比例按激活前绝对值超过 5、10、20 计算。
- `summary.tsv` 按模型、组对逐读段指标取等权平均，二值列均值为组内占比。
- `cross.tsv` 的 `gate_ijk` 是有效帧的平均门控概率，三位分别指定 encoder、长度 TCN（含输入投影）、Gate 线性层来自 C2 或 C3。`222`、`333` 必须复现原值。替换实验只比较门控，不能证明训练时的因果关系。
- `gradients.tsv` 使用原 train split 各标称长度前两条读段组成两个固定批次，每批取一个匹配的参考 head。记录各加权 loss 在裁剪前的梯度范数及余弦相似度。`connected=false` 表示没有计算路径，范数为零表示路径存在但梯度为零。关闭 dropout，不能据此还原实际训练轨迹。
- `complete.json` 记录版本、输入、固定样本、配置和输出校验值。执行异常时查看 `failure.json`。

## 合成测试

```bash
PYTHONPATH=src:src/bonito:diagnostics/v5b_gate_diagnostic \
  src/bonito/.venv/bin/python -B -m pytest -p no:cacheprovider -q diagnostics/v5b_network_diagnostic
```
