# V5-E · Gate 与持续时间诊断

使用完整 V5-D（2,048 步）的 D4、D10、D6 终点，冻结模型。沿用 V5-D
的标称构建弱标签、速度、左闭右开原始样本坐标和原验证批次。只分析 validation，
不训练，不读取 test，不修改已有模型、结果或数据集制作入口。

## 运行

从项目根目录执行。Git 同步本目录和原有诊断依赖，运行机需有
`src/bonito/.venv`。通过环境变量 `HOLYPOLY_WORK_ROOT`、
`HOLYPOLY_DATA_ROOT` 或 `configs/local.yaml` 指定本机目录。外部 results
需保留 V5-D 原目录以及其记录的 V5-C trajectory、V5-B length_mechanism
和 length_limits 归档，其中包括模型终点和标准化信号缓存。
只使用自己信任的 checkpoint。路径按本机结果目录和运行名重建。

```bash
export GPU_ID=0
diag=diagnostics/v5e_gate_mechanism/run.sh
src=v5d-20261227T112403Z
name="v5e-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

- 默认为只读预检。核验历史结果表、摘要、读段顺序、速度和积分，检查缓存与权重文件属性。
  实际回放时再校验所需信号缓存和权重的 SHA256，逐批核对原始 Gate 积分、
  原回归输出（容差 0.01 nt）、阈值分组和共享状态。
- GPU 部分的 `--smoke` 仅用一批 16 条 150 nt，检查链路。正式默认取
  60、80、100 nt 各 32 条，150 nt 取 96 条，共 192 条。用 `--blocks 1`
  可降至 96 条。按原始批次固定种子抽样，未按模型输出挑选。
  P1、P5 始终使用已有验证结果表，不受 GPU 抽样数量影响。
- 单独运行一项时用 `p0` 至 `p5` 替换 `all` 并给每次运行新名字。
  例如 `bash "$diag" p5 --source "$src" --name "$name-p5" --run`。
  P1、P5 单项只需 CPU，无需信号和权重。整套优先用 `all` 共享读取和前向。
- 单张 RTX 3090 上按历史诊断估算，小样本约 1–4 分钟，正式约 3–12 分钟。
  两次分别校验约 2,803 和 3,405 MiB 的缓存文件，以及每次约 1,030 MiB 的权重，
  计入读取和解包合计约 10–18 GiB 逻辑读取。只提取抽中记录的信号片段。
  建议预留 10 GiB 显存、1 GiB 外部磁盘空间。机械盘负载可能显著影响时间。
- 输出在 `<work_root>/<results_dir>/v5e_gate_mechanism/<name>/`。
  `plan.json` 记录来源、版本与配置，`complete.json` 是成功标志，失败查看
  `failure.json`。不覆盖旧目录。请把含 read ID 的表保留在工作目录。

## 结果表

每项有 `pN_reads.tsv`、`pN_summary.tsv`。D4 对应训练上限 150 nt，
D10 对应 100 nt，两者均使用可靠性修正速度和 0.5 的零长度权重。
D6 的上限为 100 nt，使用原始速度和 1.0 的零长度权重。
三组均为 β=0、无退出偏置。回归值为
`6 × α × sum(Gate) / clip(s_local, 4, 60)`。使用原始回归和共享状态，
早期判零后的 `combined_nt` 不参与分解。所有配对差均为 D10 减 D4。

| 项目 | 如何解读 |
|---|---|
| P0 逐帧对齐 | `p0_frames.tsv` 按候选起始帧 0 对齐。看 `p0_deciles.tsv`、`p0_thirds.tsv` 中哪些区间的 `delta_gate_nt` 最负。它按两组 α 的均值换算，分区相加得到 Gate 对预测差的贡献。closed、opened 以归档阈值判定。 |
| P1 持续时间曲线 | 三组各使用全部 6,996 条归档，按标称长度分层，每 25 帧或 30 ms 分箱。另见 `p1_slopes.tsv`，每 100 帧估计 Gate 积分对有效帧数的斜率，500 帧起合并。少于 30 条或不足 5 个不同帧数时不估计。斜率接近 0 表示该段观测关系平缓，需与 P2 一起判断。 |
| P2 受控延长 | 从候选内部匹配平台抽取 48 帧（288 samples），保持奇偶相位，插入 1、2、4、8 份，速度和原后缀保持不变。看 `marginal_gate`、`marginal_response` 是否随剂量下降，以及 `inserted_nt` 是否被 `retained_delta_nt` 抵消。四档共用支持集合，缺供体或空间不足记录在 `p2_support.tsv`。合成时长等效量不验证真实长尾。 |
| P3 组件交换 | `gate_000` 到 `gate_111` 以三位分别表示 encoder、TCN（含输入投影）、Gate 输出投影，0 取 D4，1 取 D10。按六种替换顺序平均边际变化。三项 nt 贡献之和为 `gate_nt`，再加 `alpha_nt` 应还原预测差。混合网络只用于定位差异。 |
| P4 D6 相位 | 比较 `all_0101`、`all_1010`、`flip_fraction`、`near_half` 和 `effective_alpha`，区分隔帧开门与每帧约 0.5。奇数帧数时末帧保留在积分里。训练中的 α 见 `p4_history.tsv`，逐帧相位只测最终模型。 |
| P5 固定困难组 | 固定 D4 的 Gate、α，比较原 199 条与其余 800 条 150 nt。对照可靠性修正、原速度、最近两个头部窗口、头部中位、全 read 和训练中位速度。看全开仍低于 140 nt 的 `below_ceiling_band`、`released`、`new_limited` 和实际回归 `gained10`、`lost10`。另见 `p5_consensus.tsv`、`p5_by_boundary.tsv` 和排除头部回退及失败的 `p5_usable.tsv`。 |

P0–P4 分组均值按 read 等权，布尔量均值是比例。P5 以条数报告，保留共享判零和失败。
计时参照来自归档 move 窗口或训练统计，彼此可能相关。边界风险、候选到达 read 末端和
全开长度不足都不能证明分子截断。所有容差均相对标称构建弱标签，不能据此宣称逐 read
真实准确率或超过 150 nt 的泛化性能。
