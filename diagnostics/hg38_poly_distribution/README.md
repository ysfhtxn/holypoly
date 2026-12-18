# hg38 基因组 poly(A/T) 长度审查

统计覆盖输入 FASTA 中的全部序列记录，包括其中的替代、未定位和未放置序列。
按 FASTA 给定的方向分别统计 A 和 T。碱基大小写等价，FASTA 折行保留序列连续性，
模糊碱基和记录边界终止片段。计数单位是实际出现的片段，长度从 1 nt 开始。

- **连续片段**按最大连续 A 串或 T 串的长度计数。
- **允许中断的候选**按项目序列候选的默认阈值统计。相邻目标碱基之间最多有 2 个
  非目标碱基，最大片段至少含 10 个目标碱基，目标比例至少为 80%。长度取首尾
  目标碱基覆盖的完整跨度。搜索覆盖每条序列的全长。

`outputs/poly_length_distribution.tsv` 每行对应一个整数长度。`exact_*` 为连续片段数，
`candidate_*` 为允许中断的候选数。`outputs/summary.json` 记录参考序列规模、判定阈值、
各分布总数和最长长度。PNG 和 SVG 的横轴为实际长度，纵轴为对数计数。

## 复现

在项目根目录用现有 Python 环境和 C++17 编译器运行。将 `HG38_FASTA` 设为参考序列路径，
并指定一个新的输出目录。

```bash
HOLYPOLY_WORK_ROOT="$PWD/diagnostics/hg38_poly_distribution" \
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  diagnostics/hg38_poly_distribution/audit.py \
  --fasta "$HG38_FASTA" \
  --output-dir diagnostics/hg38_poly_distribution/outputs-rerun
```

参考序列由 `scan.cpp` 单次顺序读取。合成测试以正则表达式和仓库的
`terminal_candidates` 为对照，检查大小写、折行、模糊碱基、记录边界和候选阈值。

## 将短片段归入 0 nt 后重绘

`outputs_lt5_as_zero/` 中的 0 nt 表示原长度为 1–4 nt 的片段。重绘使用原计数表。

```bash
HOLYPOLY_WORK_ROOT="$PWD/diagnostics/hg38_poly_distribution" \
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -B \
  diagnostics/hg38_poly_distribution/replot.py \
  --input-dir diagnostics/hg38_poly_distribution/outputs \
  --output-dir diagnostics/hg38_poly_distribution/outputs_lt5_as_zero_rerun \
  --zero-below-nt 5
```
