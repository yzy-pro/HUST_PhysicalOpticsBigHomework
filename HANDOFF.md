# 集成偏振旋转器研究交接日志

**2026-12-28 · 物理光学第 6 题 · 结果版本 [810f637](https://github.com/yzy-pro/HUST_PhysicalOpticsBigHomework/commit/810f6371fca995d7652fcff5347d079690c50dda)**

本次停在三维验证、加工初筛和课程材料更新完成之后。**没有正在等待回收的本轮仿真任务。没有找到同时满足光学目标与实际工艺要求的可流片设计。** 用户把物理可实现性放在首位，暂未指定代工厂，已同意用公开工艺作初筛并标出未验证项。

[课程报告第 3.10 节](report/main.pdf#page=28) · [答辩第 13–14 页](slides/defense.pdf#page=13) · [详细实验记录](experiments/nsga3/joint/process.md) · [三维结果总表](experiments/nsga3/joint/process_fdtd.csv) · [版图检查](experiments/nsga3/joint/mask_check.csv)

## 先看结论

- **保留 P 作为光学对照。** 在 10 nm 网格，P 的 216 个点全部通过基本要求。12 nm 网格却有一个点失效。三档网格共同通过的整数波长为 1530–1564 nm。其 50 nm 横向间距低于本轮参考下限。
- **H 没有稳定改善 P。** 仅将每侧第三级从 1000 缩短至 900 nm，三档网格都有失效点。最差工况从 X 转为 V，共同通过范围缩到 1532–1562 nm。不能拿早期双模估算的全部通过代替三维结果。
- **W 可用于研究放宽槽宽的代价。** 80 nm 双槽和 90 nm 端头通过两项平面数值检查，但在 12 nm 网格仅通过 25/216 点，连标称工况也只有 25/72。两种联合偏差均为 0/72。[W 的 GDS](experiments/nsga3/joint/W_review.gds)仅用于审阅，图层为逻辑编号，不能直接投片。
- **下一次若继续优化，建议先处理端口。** 上层横移 5 nm 就使两个本征模明显混合。应先确定可制造的堆叠、对准范围与实际馈入偏振，再优化中央段长度。若工艺只提供单层硅，应重新选择器件架构。补完历史队列本身不能解决这些问题。

## 判断依据

N 是标称尺寸。V 为上层减薄 2 nm、层间槽加宽 2 nm。X 为上层增厚 2 nm、横向槽加宽 2 nm。每个工况分别输入 TE、TM，在 1530–1565 nm 每隔 1 nm 取一点。每行 216 点，取最差值。基本要求为 ER > 20 dB 且 IL ≤ 0.40 dB，严格要求另加 PCE ≥ 99.9%。两模转换效率 PCE 的分母仅含两个输出基模，目标模功率占入射功率的比例另见总表 min_target。

| 方案 | 横向网格上限 | 最低 ER | 最大 IL | 基本通过 | 严格通过 |
|---|---:|---:|---:|---:|---:|
| P | 15 nm | 20.143 dB | 0.2579 dB | 216 | 71 |
| P | 12 nm | 19.965 dB | 0.2568 dB | 215 | 70 |
| P | 10 nm | 20.243 dB | 0.2580 dB | 216 | 72 |
| H | 15 nm | 19.995 dB | 0.2565 dB | 215 | 65 |
| H | 12 nm | 19.798 dB | 0.2553 dB | 213 | 62 |
| H | 10 nm | 19.846 dB | 0.2564 dB | 214 | 72 |
| W | 12 nm | 13.776 dB | 0.3705 dB | 25 | 0 |

![P、H 三档网格的联合偏差](experiments/nsga3/joint/process-grid.png)

P 的 12 nm 失效点在 X、1565 nm、TM。逐波长重投影仍为 19.954 dB。H 的 10 nm 最差点在 V、1530 nm、TM。所有通过数均按未舍入功率判断。跨网格和工况取交集后，P 与 H 均无一个波长同时满足全部严格条件。仅检查离散样本，未证明网格收敛、连续带宽或实际良率。[共同通过区间](experiments/nsga3/joint/hp_windows.csv) · [H 减 P 的配对差值](experiments/nsga3/joint/hp_pairs.csv) · [端口重投影](experiments/nsga3/joint/basis_summary.csv)

### 结构与筛选记录

| 结构 | 右上三级宽度 nm | 每侧三级长度 nm | 中央左上 / 右下宽度 nm | 中央长度 μm | 总长 μm |
|---|---|---|---|---:|---:|
| P | 145 / 110 / 80 | 400 / 400 / 1000 | 240 / 145 | 9.40 | 13.00 |
| H | 145 / 110 / 80 | 400 / 400 / 900 | 240 / 145 | 9.40 | 12.80 |
| W | 150 / 120 / 90 | 400 / 400 / 440 | 230 / 140 | 18.00 | 20.48 |

端口四根硅线均为 180 × 180 nm，出口镜像恢复，总长不含端口延伸。P、H 双槽标称 50 nm，W 双槽标称 80 nm。参数见 [P/Q](experiments/nsga3/joint/selected.json)、[H 的定义](experiments/nsga3/joint/geometry.py)、[W](experiments/nsga3/joint/wide_selected.json)。

H 与 G 的组合已在 MODE 双模模型中搜索 27 种截面组合 × 131 个第三级长度。直接把 G 的右下分级宽度加入 H 得到 HG，再优化得到 J。增加两组单槽加宽 5 nm 的工况后，H、HG、J 在五工况的最低 ER 依次为 16.59、15.72、17.73 dB。HG 估计损耗更低，三者均保留 50 nm 间距。HG 和 J 没做三维仿真。W 另有 116,568 组初筛尺寸与局部微调，未达到标称 25 dB 筛选偏好。[组合数据](experiments/nsga3/joint/mix_summary.csv) · [宽槽筛选](experiments/nsga3/joint/wide_summary.csv)

### 工艺限制

[参考规则](https://www.appliednt.com/nanosoi/sys/resources/rules/)对指定低占空比条件下的硅全刻蚀，列出最小线宽 60 nm 和同层最小间距 70 nm。未确认局部密度条件。这两个数字不能替代完整设计规则检查，也不能用于认定层间氧化物厚度合格。[公开平台堆叠](https://www.appliednt.com/nanosoi/sys/resources/specs/)为单层 220 nm 硅。本设计需要上下两层各 180 nm 硅，需定制工艺确认。已有[晶圆键合水平槽研究](https://doi.org/10.1063/1.3070541)，尚无法据此确认本器件可生产。

- KLayout 检查中，W 每侧外扩 5 nm 后同层间距降为 70 nm，每侧内缩 5 nm 后最窄线宽为 80 nm。单独考虑侧壁相对竖直外倾 2° 时，底部间距约 67.43 nm。倾角与偏置是人为压力测试。
- 上层横向平移 ±5 nm 后，在 1550 nm、2 nm 截面网格上，H、W 的两模 TE 分量均接近 52% 和 48%。原标签要求一模超过 90%、另一模低于 10%。标记 ambiguous 的样本不填 ER、IL，不能补零或计为通过。[H 细网格](experiments/nsga3/joint/stress_H_d2.csv) · [W 细网格](experiments/nsga3/joint/stress_W_d2.csv)
- 还缺真实材料色散与吸收、侧壁与圆角统计、层间对准、工艺密度、完整设计规则及实测器件。不得把固定折射率模型结果写成流片结论。

## 工作区与数据位置

原仓库为 [yzy-pro/HUST_PhysicalOpticsBigHomework](https://github.com/yzy-pro/HUST_PhysicalOpticsBigHomework)，分支 master。下文均用仓库根目录相对路径。先阅读 [AGENTS.md](AGENTS.md)。当前研究入口是 `experiments/nsga3/joint/`。与仓库并列的 nsga3、robust3、unequal3 等为早期本机实验，文件名可能相同。

| 内容 | 位置和状态 |
|---|---|
| 三维验证 | joint 目录下的 h_gpu_coarse、h_gpu_fine、p_gpu_fine、w_gpu 四个批次，每批有 band.csv、runs.json、summary.csv 三类文件 |
| 原始仿真工程 | `experiments/nsga3/runs/joint/`，本机 30 个 FSP 约 1.81 GB，H 18 个、P 6 个、W 6 个。同目录有功率、请求、网格元数据与日志。Git 不含这些工程 |
| 截面缓存 | `experiments/nsga3/mode/joint/process/`、`stress/`、`stress2/`，仅本机。不要将历史六种中央线宽的缓存与新版八种宽度的库混用 |
| 版本衔接 | 远程 05b5a18 的换机与待算检查已合并。P 的 10 nm 另有 CPU 归档。216 点 CPU/GPU 最大 ER 差 0.000642 dB 以内。全局归档计 CPU 一份，本次工艺表取 GPU 一份。[差值](experiments/nsga3/joint/p_backend_deltas.csv) |
| 课程材料 | [报告](report/main.pdf) 33 页，第 3.10 节为正文 24–26 页，PDF 第 28–30 页。[放映版](slides/defense.pdf) 14 页，正片 1–8 页，工艺备用页 13–14。[讲稿](slides/defense-notes.md) 已同步 |

## 交接时的复核与剩余事项

本机使用 Windows、Lumerical 2025 R1、RTX 4060 Laptop GPU、Python 3.13.5、NumPy 2.1.3、pandas 2.2.3、numba 0.61.0、Matplotlib 3.10.0 和 KLayout 0.30.14。课程报告及答辩用 XeLaTeX 编译。原项目 18 项、联合优化 9 项测试通过。以下在仓库根目录的 PowerShell 执行，仅读取归档和检查数值，无需启动商业求解器。换机后用实际 Python 路径。

```powershell
$py = 'F:/anaconda/python.exe'
git status -sb
git log -3 --oneline
& $py -m unittest discover -s src
Push-Location experiments/nsga3/joint
try {
    & $py -m unittest discover -v
    & $py archive.py --pending
    & $py -c "from archive import table; from process_report import check_fde; [table(n) for n in ('h_gpu_coarse','h_gpu_fine','p_gpu_fine','w_gpu')]; check_fde('wide'); check_fde('mix'); print('OK')"
} finally {
    Pop-Location
}
```

1. **原 P/Q/H/G 队列现余 10 组、20 个工程。** Q 只缺标称 10 nm 的 TE、TM 两个工程。G 缺 15、12、10 nm 下 N、V、X 各双输入，共 18 个。P、H 已齐。W 独立归档。先看实时清单，旧文档的“38 个”是历史记录。暂无继续计算的指令。
2. 若新任务明确要求补齐旧队列，先核对平台与磁盘，按需做 Q，再决定是否仍有必要算保留 50 nm 槽的 G。已有 H 的批次不要重复导出。完整 P/Q/H/G 比较需要整组数据。工艺专用核查可单独运行，重绘和完整复算见[操作说明](experiments/nsga3/joint/process.md)。
3. 课程材料保留组员、汇报人、贡献与个人感想占位，须由本人提供。未导出 Word。课程源码包排除数据和缓存，保留本地研究文件。
