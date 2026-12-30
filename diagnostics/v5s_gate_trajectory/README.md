# V5-S 训练后期的 Gate 变化

单 GPU 诊断。用同一次 V5-R 的四个 512 步 checkpoint 续训到相同步数，
再独立训练两组 Pair + T1 Nearest。保留旧数据制作、训练及诊断入口。
只用验证集观察轨迹，沿用构建标称弱标签，不访问 test，不根据验证结果更改训练。

## 运行

在仓库根目录按机器配置 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`
或 `configs/local.yaml`。运行机需要 Bonito 独立环境、V5-R 的完整正式归档和
上游历史结果、信号缓存、计时表、V5-A 配套 manifest 和初始权重。

```bash
export GPU_ID=0
diag=diagnostics/v5s_gate_trajectory/run.sh
src=v5r-20261229T133955Z
name="v5s-$(date -u +%Y%m%dT%H%M%SZ)"
steps=2048
echo "$name"

bash "$diag" all --source "$src" --name "$name" --steps "$steps" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --steps "$steps" --run
```

默认只读预检，不加载模型、训练 manifest、信号或 GPU。输出目录为工作目录下的
`results/v5s_gate_trajectory/<name>/`。拒绝已有目标和符号链接重定向。
只从 V5-R 续训，当前不支持从中断的 V5-S 目录自动恢复，重跑请使用新名字。

| 预算 | 全套新增优化步数 | 观测 | RTX 3090 单卡估时 |
|---|---:|---|---:|
| `--smoke` | 12 | 112 条，四组 512→514，两组 0→2 | 3–8 分钟 |
| `--steps 1024` | 4,096 | 512 至 1,024 共 5 次 | 1.5–2.5 小时 |
| `--steps 2048` | 10,240 | 512 至 2,048 共 9 次 | 3–4.5 小时 |

估时按 V5-R 的分段记录推算，GPU 忙时可能更长。建议单卡显存 24 GiB、主机内存
至少 16 GiB。每次使用最多约 3.33 GiB 的已有信号缓存、489 MiB 训练输入、
59 MiB 计时窗口和 1.34 GiB 的 V5-R checkpoint。包括校验与重复初始化，
每次预计逻辑读取约 12–20 GiB，输出约 2–4 GiB 加缓存。两次建议预留 10 GiB。
短版不会覆盖 1,024 步之后的变化。smoke 只检查链路，跨预算的比较在 smoke 中
以各自为参考，模型目录的 `training.json` 记录实际步数与抽样。根目录
`training_config.json` 记录共享输入的最长调度。

## 单项入口

每次 `all` 去重后只训练六组。以下命令供单独运行某项时任选，分别启动会重复训练。
变量沿用上面的设置。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --steps "$steps" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --steps "$steps" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --steps "$steps" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --steps "$steps" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --steps "$steps" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --steps "$steps" --run
```

| 阶段 | 比较 | 单独训练组数 |
|---|---|---:|
| P0 | 原始 D10 的 Gate 轨迹及每条 150 nt read 首次观测到频繁交替的步数 | 1 |
| P1 | D10 Pair 与原始 D10，训练上限 100 nt | 2 |
| P2 | D4 Pair 与原始 D4，训练上限 150 nt | 2 |
| P3 | 两种上限各比较 Pair + Nearest 和 Pair | 4 |
| P4 | 六组各自对照 512 步，分解 Gate、α 和 Rate 对预测变化的贡献 | 6 |
| P5 | 终点与各自同上限基线比较，检查 0 nt 背景、failure 及历史困难组 | 6 |

## 训练和结果判读

- 训练前校验 V5-R checkpoint 摘要，复原模型、AdamW、Python 和 Torch CPU/CUDA
  随机状态。按相同的抽样顺序从第 513 次更新继续，不重用前 512 步的训练样本位置。
  复算 512 步观测面板，要求预测最大差 ≤0.01 nt、Gate 平均覆盖率最大差 ≤0.0001、
  α 差 ≤0.0000001、共享状态一致。任一不符会停止。新分支从共同初始权重独立
  训练，Pair 在 sigmoid 前共享有效帧对的平均 logit，T1 Nearest 取 β=0.10。
- 长度 Huber（δ=10 nt）、状态 CE、参考 head CTC-CRF 的系数沿用 1、1、0.1，
  0 nt 长度权重 0.5。仅解冻最后一个 Transformer 层和 Poly heads。沿用 V5-D
  速度分母、两种长度上限的抽样与按文件留出的早期判零。0 nt 与 failure 分开。
- 正式观测步数为 512、640、768、896、1024、1280、1536、1792、2048。
  `scope=panel` 固定使用同一批 1,204 条 read，包含全部 999 条 150 nt 和其中
  199 条历史困难 read。其余长度各取约三分之一、三分之二位置的原生批次。
  `scope=endpoint` 使用完整 6,996 条验证 read。两种范围有重叠，请分开查看。
- `resume_check.tsv` 保存恢复核对结果。`baseline_drift.tsv` 在 2,048 步对照
  本次运行包含的原始 D4、D10 和历史 V5-D 终点。请先检查数值及状态差异。
  `overview.tsv` 及 `p*_summary.tsv` 的 raw 和 early_zero 分别为原始连续输出和
  早期判零后的输出。非失败 read 的偏差基于标称长度，失败不计为命中。
- `p0_onset.tsv` 记录相邻 Gate 开闭翻转比例首次达到 0.5 的观测点，未达到则为
  NA。观测点之间的实际起始步未知。P4 在同一 read 和速度下先固定起点 α，替换
  Gate，再替换 α，最后计算局部 Rate 修正之差。三项相加应还原原始预测差。
  `p5_focus.tsv` 的上限按有效帧全部打开且 Rate 取允许最大值计算。
- 各组目录有分段损失、逐 read 表、未填充 Gate 数组和终点 `final.pt`。
  根目录 `complete.json` 表示所选阶段全部完成。运行出错时查看 `failure.json`。
