# 速度收缩、Rate 上限与边界诊断

本轮只用 CPU 读取已完成的验证结果表。P0、P1、P2、P5 覆盖 6,996 条
验证 read，P3、P4 使用上轮 192 条面板的配对干预。无需 GPU、信号缓存、
模型权重或训练 manifest。原数据集、模型、训练和诊断入口保持不变。

## 运行方法

从仓库根目录运行。按本机情况设置 `configs/local.yaml` 的工作目录和数据目录，
或者导出 `HOLYPOLY_WORK_ROOT`、`HOLYPOLY_DATA_ROOT`。环境变量优先。
使用 Bonito 现有独立 Python 环境。需要保留 transfer、length limits、
length followup 和 length mechanism 各级完成记录及其结果表。

```bash
diag=diagnostics/v5b_speed_limits/run.sh
src=transfer-20261225T165744Z
name="speed-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

一次运行涉及约 20 MiB 历史结果，含校验预计读取约 40–60 MiB。
普通 CPU 预计几秒到 1 分钟，建议外部工作目录预留 50 MiB。
默认仅预检，`--smoke` 在两个群体各标称长度内按归档顺序取前 16 条。
各项可独立运行，例如只做 P2 时使用下列命令。

```bash
bash "$diag" p2 --source "$src" --name "$name-p2" --run
```

每次使用新名称。结果在 `<work_root>/<results_dir>/v5b_speed_limits/<name>/`，
成功时生成 `complete.json`。每项包含 `pN_summary.tsv` 和 `pN_reads.tsv`。
逐 read 结果只保留在工作目录内。

## 读表方法

各项以这次 transfer 的冻结 original 为准。核验完成记录、模型标识、原始
预测、Gate 积分、验证顺序和面板。更早的 mechanism 只提供速度离散度等
时序证据。标称长度仅用于验证分组、对照评价和 P2 的目标范围。
速度、Gate、Rate 的方案不会按标称长度选择分支。

- **P0 连续收缩**。以每 nt 的样本数表示速度参数。训练集中位数为 m，
  局部值为 s，分母为 `s^(1-w) × m^w`，按原模型范围截断。
  w 从 0 到 1，每次增加 0.1。`median_000` 为原值，`median_100` 为训练中位数。
- **P1 自适应速度**。`dispersion` 的中位数权重为 1 减归档可靠性权重，
  该权重由局部速度的对数标准差计算。`variable_only` 只将原速度标记为
  variable 的 read 替换成训练中位数。`variable_dispersion` 取两种权重乘积。
  `duration` 按候选原始时长在 300–500 ms 之间从 0 线性增至 1，区间外取端点。
  `duration_dispersion`、`duration_variable` 分别将时长权重与离散度权重、
  variable 指示量相乘。候选时长可能包含背景或停滞。
- **P2 理论上限**。对于低于标称长度超过 10 nt 的 read，在固定候选区间、
  s_local 和模型参数下考察 Gate 全开。互斥的四组依次为最大 Rate 下仍不足、
  当前 Rate 下不足但理论上限可达、当前 Rate 下进入 ±10 nt、当前 Rate 下超过上界。
  `native_gate_unreachable` 单列保留原 Gate 时的上限，不能加进上面四组。
  上限仅表示数学约束，不能保证模型能够学到相应输出。
- **P3 边界变化**。复用 transfer P2 的 10 个偏移。令 D 为有效帧数乘步幅再除以
  固定 s_local，g 为平均 Gate，L 为回归输出。比较干预前后的三个加项
  `αD`、`αD(g−1)`、`L−αDg`。三项的有符号变化之和必须等于长度变化。
  最后一项是 Gate 加权后的 Rate 残差，包含两者交互。保留末帧完整积分。
  这是代数分解，各项不能单独解释成因果效应。
- **P4 上下文与位置**。用 transfer P5 匹配同一 read、窗口和前缀长度。
  依次比较右侧补零、前置零值并裁回、等长真实上游并裁回、真实上游也进入
  辅助头。对应 `suffix_padding`、`position_with_zero`、`encoder_content`、
  `head_support`。四段有符号变化应加和为 `total`，状态变化分别统计。
  `common_zero_shift` 是固定 576 个采样点的补充对照。位置和前置零值仍然
  耦合，无法单独识别纯位置效应。
- **P5 联合对照**。4 种速度方案各配 Gate、Rate 的开关组合，共 16 组。
  `g1` 令 Gate 向 1 插值，`r1` 令完整帧 Rate 向 1 插值。强度分别为
  0.10 和 0.25 乘以时长权重，保留交互项。`local_g0_r0` 为原始模型。
  这些只改变离线积分，状态保持原始调用。各参数是探索性对照，可用
  `--ramp-ms 300 500 --gate-mix 0.10 --rate-mix 0.25` 显式指定。

P0、P1、P5 的 `within10` 为相对构建标称长度处于 ±10 nt 内的比例。
`ae_gain_nt` 为原始平均绝对偏差减去对照后的数值。正值表示更接近标称长度。
`gained10`、`lost10` 为配对进出范围的条数。分别查看 all、positive、
20–100、150、各速度可靠性和质量分组。0 nt 为合法负标签，failure 单列。
这些结果仅适用于当前验证样本的弱参考诊断，不能视为逐 read 真值上的
正式准确率。不同方案的选择仍需独立数据复核，不能推断超过 150 nt 的表现。
