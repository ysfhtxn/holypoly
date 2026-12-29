# V5-P 奇偶帧 Gate 与长度外推

独立诊断入口，继承 V5-O 完整归档以及 V5-N、V5-D 的来源校验。只评估既有
validation，使用构建标称弱标签。D10 的原训练、Rate 训练和早期判零校准
上限均为 100 nt。D4 见过 150 nt，只参与描述性对照和历史困难组分析。
本轮不启动训练，不改变 loss、标签或切片，不读取独立 test。

## 一次执行 P0–P5

从仓库根目录执行。设置运行机的 `HOLYPOLY_WORK_ROOT` 与
`HOLYPOLY_DATA_ROOT` 或配置 `configs/local.yaml`，保留原有 Bonito 独立环境。
下方的 `--nearest` 同时比较 P4 的全局和最近两窗 T1 Rate，需要可信的
V5-D D10 权重、V5-N 的 `d10_nearest_b100/rate.pt`、V5-C trajectory 回执
与 V5-B length_limits 的信号缓存。去掉三处 `--nearest` 可用 CPU 运行六项，
P4 只比较全局 T1 Rate。两种方式都要求 V5-O、V5-N、V5-D 的归档结果和回执。

```bash
export GPU_ID=0
diag=diagnostics/v5p_gate_phase/run.sh
src=v5o-20261229T104326Z
name="v5p-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --nearest --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --nearest --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --nearest --run
```

未加 `--run` 时只读预检结果表、Gate、元数据和所需文件属性。每次写入用新名。
输出位于工作目录的 `results/v5p_gate_phase/<name>/`。查看 `complete.json`
确认成功。运行期间报错会保留 `failure.json`。smoke 只验证链路，按文件和标称
长度各取一条、补一条困难 read，并保留它们的原始批次。本次来源为 208 条，
正式版为 6,996 条。

## 单项命令

沿用上面的变量。已执行 `all` 时无需再跑单项。若已跑 CPU 版，可用下方 P4
单独补充最近两窗分支，它会用完全相同的规则重新计算校准系数。

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p1 --source "$src" --name "$name-p1" --run
bash "$diag" p2 --source "$src" --name "$name-p2" --run
bash "$diag" p3 --source "$src" --name "$name-p3" --run
bash "$diag" p4 --source "$src" --name "$name-p4" --nearest --run
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

## 读表

| 阶段 | 对照内容 | 首读文件 |
|---|---|---|
| P0 | D4、D10 的奇偶帧均值、相邻帧和隔一帧的开关变化率 | `p0_summary.tsv`、`p0_by_frame_bin_start.tsv` |
| P1 | 分奇偶双向交换 D4/D10，帧对内复制、均值、最大值和 D10 分级补偿 | `p1_overview.tsv` |
| P2 | 完整帧对的总和、差、双开、单开、双闭及末帧贡献 | `p2_summary.tsv`、`p2_pairs.npz` |
| P3 | 仅用其余文件的 1–100 nt 正长度校准补偿系数 | `calibration.tsv`、`p3_overview.tsv` |
| P4 | D10、仅修正 Gate、仅加 T1 Rate、联合修正 | `p4_overview.tsv`、可选的 `nearest_replay.json` |
| P5 | 199 条历史困难 read 与其余 800 条的时长上限和速度敏感性 | `p5_summary.tsv`、`p5_speeds.tsv` |

- 原始 sample 坐标为 0-based 左闭右开。每条 read 从有效帧 0 起独立配对。
  P0 以来源的 0.5 为阈值，`frequent_flips` 数相邻帧变化率 ≥0.5 的 read。
  每 50 帧分一档，另按标称长度、质量、速度和 POD5 文件分组，read 等权。
- P1 的 `donor_even` 包括落单的末尾偶数帧，`donor_odd` 只交换奇数帧。
  `copy_even` 将偶数帧复制到奇数帧，`copy_odd` 反向复制。完整帧对内取均值
  保持积分不变。所有帧对内操作保留落单末帧。D4 供体及全网格结果只用于解释。
- P2 对完整帧对 (e,o) 记录 `mass=e+o` 和 `gap=e-o`，用 `read_ids` 与
  `offsets[i]:offsets[i+1]` 读取。落单帧的贡献单列为 `tail_nt`。
- P3 将奇数帧改为 `o + k × max(e-o,0)`，偶数帧不变。k 取 0 至 1，
  步长 0.125。轮流留出一个 POD5 文件，只在其余文件中用原始回归的
  1–100 nt 非失败样本选 k。依次按 ±10 nt 命中最多、标称 MAE 最低、k 最小
  决定，整份留出文件共用该系数。0 nt 单独检查背景代价。150 nt 标签、D4
  输出和历史困难组标记均不参与选参。这里只对新增校准做文件留出，整个验证集
  已经用于多轮探索，不能当作独立泛化评估。
- P4 固定 P3 的 k，沿用 V5-N 的 D10 冻结分支 β=0.10。全局 Rate 在一条
  read 内恒定，按归档预测与 Gate 总和之比换算新增积分。最近两窗 Rate
  随 T1 token 变化，单卡按原批次回放一次 D10，核对原始 Gate、状态和两条
  预测，再逐对累计新增积分。有效帧 Rate 存于 `p4_nearest_rate.npz`。
  P1、P3、P4 的 `overview` 为早期判零后结果，`summary` 同时报告原始回归、
  失败数和分层。注意区分 `reference` 列以及 0 nt 与 failure。
- P5 复用 D4 的 β=0.10 理论全开上限。四位 `short_pattern` 依次对应当前、
  原始、训练中位、最近两窗速度分母，1 表示上限低于 140 nt。
  `released` 和 `new_short` 相对当前速度分别计数。缺口是理论量，
  不证明真实截断，也不用于修改候选边界。

## 资源估算

CPU 版逻辑读取约 0.1–0.2 GiB，预计 15–60 秒。启用最近两窗回放后，
每次需额外校验约 3,405 MiB 信号缓存和 343 MiB 模型，含重复读取约
4–8 GiB。参考 V5-O 的单卡 RTX 3090 计时，smoke 预计 1–3 分钟，
正式版约 4–8 分钟。建议主机内存至少 8 GiB，单卡 12 GiB 以上显存。
正式输出约 0.1–0.2 GiB 加运行缓存，建议给两次执行共预留 1 GiB。
实际耗时取决于存储和 GPU。
