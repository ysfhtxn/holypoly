# V5-H · D4 的时长响应、上下文与判零

从仓库根目录执行。使用可信的 V5-G 正式 `all` 归档和它记录的 V5-F、E、
D、B 上游结果。运行名按本机 results 根目录解析。需要 `src/bonito/.venv`，
以及指向本机目录的 `HOLYPOLY_WORK_ROOT` 和 `HOLYPOLY_DATA_ROOT`，
也可通过 `configs/local.yaml` 或 `--config` 设置。环境变量优先于 YAML。

## 执行 P0–P5

```bash
export GPU_ID=0
diag=diagnostics/v5h_duration_response/run.sh
src=v5g-20261229T051752Z
name="v5h-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 默认预检，核验归档、输入文件属性和输出目录，P4、P5 在内存中计算。
  只有 `--run` 写入外部 `<work_root>/<results_dir>/v5h_duration_response/<name>/`。
  每次使用新名字，已有目录会触发报错。完成时有 `complete.json` 和表格摘要，
  执行中出错时查看 `failure.json`。
- 只跑单项可把 `all` 换为 `p0` 至 `p5`。仅跑 P4 和 P5 可执行
  `bash "$diag" cpu --source "$src" --name "$name-cpu" --run`。
  此时无需 GPU 或读取模型、信号。单独跑 CPU 项不接受 `--smoke`。
- 小样本仅将 GPU 部分缩至 16 条 150 nt 记录。正式 P0、P1 保留 192 条原始批次，
  其中 190 条有参考头片段。P2、P3 使用 96 条 150 nt 记录。P4、P5 始终读验证归档。
- 每次 GPU 回放只加载一次 D4，权重约 343 MiB。小样本和正式分别校验约
  2,803 和 3,405 MiB 的缓存。两次合计含校验和解包约 9–16 GiB 逻辑读取。
  按 V5-G 的 RTX 3090 耗时与前向次数估算，小样本 1–3 分钟，正式 7–15 分钟。
  建议单卡预留 12 GiB 显存和 1 GiB 外部空间。V5-H 尚无真实 GPU 计时。
  不训练，不评估 test，不写入历史结果。旧 V5-G P2 的单位问题不需要重跑，
  这里只读取该表的原始预测、可用性和状态作对照。

## 结果判读

每项都有 `pN_reads.tsv` 和 `pN_summary.tsv`。P0–P3 报告有效干预数 `used` 和
均值，状态布尔量的均值是比例。P0、P1 无头片段的记录留在原批次，保留原因，
不参与干预汇总。P4、P5 的命中和状态列为计数。

| 项目 | 干预或对照 | 优先查看 |
|---|---|---|
| P0 时长扫描 | 同一 read 分别固定平台中央和参考头的 576 个采样点，重复后截取等长前缀，固定速度。扫描 96–384 帧共 22 档，其中 144–272 帧每 8 帧取一点。 | `p0_curve.tsv` 的 `gate_gap` 和 `gap_nt` 均为平台减头部，再按原构建标称长度看 `p0_summary.tsv`。重复可产生周期伪影。 |
| P1 位置扫描 | 加入 96–576 个采样点，每 96 点一档。左侧占比 0、25%、50%、75%、100%，余量放右侧。 | `p1_asymmetry.tsv` 按同条 read 计算右加减左加，分拆原信号和添加背景的贡献。`added_nt` 为采样点数除以截断后的速度。 |
| P2 逐层恢复 | 沿用 V5-F 中部延长 8 份的干预。在第 5–17 层分别恢复前段或后段激活，第 4、18 层与 V5-G 核对。 | 看 `prefix_restored_nt`、`inserted_delta_nt`、`suffix_delta_nt`。三者之和为相对未修补的延长预测的变化。 |
| P3 组合恢复 | 固定种子将 128 个通道随机分为 8 组，重复 3 次。每次恢复单组、全部两组组合、两个半组集合以及 6 组和 7 组的组合。另保留不操作、全恢复对照。 | `p3_by_size.tsv` 先在每条 read 内平均。`interaction_nt` 为组合恢复量减去对应 16 通道小组各自恢复量的总和。具体通道在 `plan.json`。 |
| P4 时长上限 | 999 条 150 nt 记录，交叉比较原 α、α=1 和六种速度。保留历史 199 条与其余 800 条，按原速度和 α=1 下的偏差分组。 | `p4_by_focus.tsv` 查看两组得失。`p4_by_boundary.tsv` 查看仍低估组的边界标记。`p4_grid.tsv` 分开列出固定 Gate、全开、候选和平台时长。 |
| P5 状态一致性 | 6,996 条记录，对照原始回归、共享状态与原有早期判零合并结果。 | `p5_summary.tsv` 的 `shared_zero_gt10` 为共享状态判零且原回归大于 10 nt 的条数。`p5_cross.tsv` 保留失效状态和冲突方向。 |

沿用 D4 的原坐标、速度截断范围、标签与状态规则。所有参考值均为构建级弱标签。
±10 nt 用于描述相对标称值的偏离，10 nt 仅为一致性审计的分组阈值。
P4 排除每种速度对应的回退与失败，`always_limited` 表示 α=1 时所有可用速度
下全开上限仍低于 140 nt。`raw_gap_ms` 是以当前速度达到标称下限所差的候选时长，
无法据此判定物理截断。历史困难组带有选择偏倚。人工延长和激活干预仅用于机制分析，
不能作为真实逐 read 准确率或超过 150 nt 的外推证据。
