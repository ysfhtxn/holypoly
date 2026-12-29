# V5-G · D4 对信号内容和持续时间的响应

固定 V5-F 验证样本、D4 权重、候选坐标和逐 read 速度。P0–P2 操作内存中的标准化信号。
P3、P4 使用 V5-F 的中部延长对照。P5 复用验证归档。全程不训练、不评估 test。

## 一次执行六项

Git 同步代码后，从仓库根目录执行。先配置本机 `HOLYPOLY_WORK_ROOT` 和
`HOLYPOLY_DATA_ROOT`，或使用 `configs/local.yaml`。需要原有的
`src/bonito/.venv`、V5-F 与 V5-E 结果、V5-D D4 终点和结果表，以及 V5-B 的
`gate_transfer`、`length_limits` 和 `length_mechanism` 相关归档。
使用可信的本地 checkpoint。脚本按运行名在本机 results 目录重建上游路径。

```bash
export GPU_ID=0
diag=diagnostics/v5g_duration_controls/run.sh
src=v5f-20261229T034840Z
name="v5g-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$name"

bash "$diag" all --source "$src" --name "$name" --dry-run &&
bash "$diag" all --source "$src" --name "$name-smoke" --smoke --run &&
bash "$diag" all --source "$src" --name "$name" --run
```

预检只读历史结果表、摘要与文件属性。默认不写入，每次 `--run` 使用新名字。
实际执行时验证缓存和权重 SHA256，核对 D4 原预测、Gate 积分和共享状态。
P3、P4 还校验 8 份中部延长与 V5-F 的预测及状态。
只跑单项可把 `all` 换成 `p0` 至 `p5`，例如

```bash
bash "$diag" p0 --source "$src" --name "$name-p0" --run
bash "$diag" p5 --source "$src" --name "$name-p5" --run
```

- Smoke 回放一批 16 条 150 nt。正式 P0–P2 保留 192 条原始批次，P3–P4 用其中
  96 条 150 nt。P5 全程使用 6,996 条验证归档，单独执行仅用 CPU。
- 参照 V5-F 的单卡 RTX 3090 回放，预计小样本约 1–4 分钟，正式约 4–12 分钟。
  每次加载一个 343 MiB 模型，分别校验约 2,803 和 3,405 MiB 的信号缓存。
  两次合计考虑校验与解包约 9–16 GiB 逻辑读取，建议预留 12 GiB 显存、
  1 GiB 外部空间。尚未用实际 GPU 计时。
- 输出在 `<work_root>/<results_dir>/v5g_duration_controls/<name>/`。
  每项都有 `pN_reads.tsv` 和 `pN_summary.tsv`。成功时写 `complete.json`，
  运行中断时查看 `failure.json`。逐 read 表保留在外部工作目录。

## 如何读表

预测均取长度回归头的原始积分。同时保留共享状态的判零与失败，不使用早期判零后的合并长度。
P0–P2 的 `delta_nt` 为干预减原预测，P3–P4 为干预减未修补的延长预测。
`n` 为原总数，`used` 为实际参与汇总数，布尔字段均值是比例。

P2 的 `added_samples` 按原始采样点计。逐 read 先算等效时长
`added_nt = added_samples / clip(s_local, 4, 60)`，再算
`response = delta_nt / added_nt`，最后分别取均值。等效时长不代表增加了真实 Poly。
版本 `74d127a` 将采样点误作编码帧。解读该版的 `p2_reads.tsv` 和
`p2_summary.tsv` 时，将 `added_nt` 除以 6、`response` 乘以 6 即可。
原始预测、贡献分解和状态不受影响，无需重新回放。

| 项目 | 操作和重点 |
|---|---|
| P0 等时长替换 | `head_center` 用同一 read 的参考头部真实 576 samples 替换平台中心。另以 `head_tiled` 平铺这段信号覆盖整段匹配平台，以 `upstream` 替换为以该头部窗口末端结束的等长连续上游信号。前两项支持 190 条，第三项 189 条。比较 `inside_delta_nt`、`outside_delta_nt`、`within5`、`new_zero`。长上游区间只有头部窗口经过参考核验，平铺可引入周期性。 |
| P1 平台内部顺序 | 原匹配区间分别反转、逐样本乱序、按 12 samples 成块乱序。块乱序保留不足一块的尾部。随机种子来自原实验与原验证序号。比较 `gate_mae` 和 `abs_delta_nt`，检查局部改变是否互相抵消。 |
| P2 保持候选不变 | 在左侧、右侧或两侧各半加入同一头部片段，总量分别为 288 和 576 samples。即使添加在右侧，供体也来自同一条 read 的上游。按原始 sample 重叠拆分混合帧，检查 `background_nt + retained_delta_nt` 是否对应净变化，另看原匹配平台的 `platform_delta_nt`。 |
| P3 投影通道 | 仅在延长后原前段，依次将 TCN 输入投影的 128 个输出通道置零或换回同一 read 未延长时的激活。对照为不操作和全部通道恢复。查看 `p3_ranked.tsv` 中的 `prefix_restored_nt` 与 `other_delta_nt`，前者为正表示前段积分增加。通道效应可能相互作用。 |
| P4 逐层激活替换 | 在卷积层、Transformer 第 1–4 层和末层分别换回一侧的原激活，另一侧与插入段在替换处保留延长状态，继续前向传播。对比前部、后部两种修补的 `prefix_restored_nt`、`inserted_delta_nt`、`suffix_delta_nt`。 |
| P5 解析公式 | 同一速度下对比候选原始样本数除以速度、匹配区间总样本数除以速度、D4 回归，以及带 α 的平台与全开对照。主表只比较具备匹配平台且未失败的共同记录，另提供按方法可用样本统计的 `p5_available.tsv`。缺平台记为缺测，0 nt 仍是合法标称负标签。 |

这些干预衡量模型敏感度。移除或打乱信号可能产生偏离真实分布的样本。参考头部与匹配平台均沿用
历史暂定边界，标称构建长度是弱标签。不能由此断言真实逐 read 准确率或超过 150 nt 的外推能力。

