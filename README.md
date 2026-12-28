# 集成偏振旋转器｜双模干涉、截面复现与三维传播

[研究交接日志（2026-12-28）](HANDOFF.md) 汇总三维验证、加工限制、原始文件位置和待算清单。

[固定高度三级工艺筛查](experiments/nsga3/joint/process.md) · [三维结果](experiments/nsga3/joint/process_fdtd.csv) · [版图检查](experiments/nsga3/joint/mask_check.csv)。新增 H 三档网格、P 细网格和 W 宽槽三维验证。P、H 的 50 nm 横向槽未通过所选间距初筛，W 的 80 nm 双槽未满足光学要求。报告第 3.10 节及答辩第 13、14 页给出工艺限制。当前没有获准流片的设计。

[LaTeX 报告（个人信息待填）](report/main.pdf) · [Beamer 答辩放映版](slides/defense.pdf) · [主文件](report/main.tex) · [仿真配置](configs/wang2015.toml)。已完成双模理论、自编 Yee 与 MODE 截面对照、高度投影扫描、三维 FDTD 双输入试算、候选长度复核与数值敏感性检查。已在 15 / 12 nm 两档横向网格上分别对照突变与单台阶两种结构，台阶方案均通过 C 波段八点双输入插损检查，另完成 49 组尺寸联合偏差的双模分析；未证明全带达标或网格收敛。

参考：[论文逐页笔记与复现计划](references/Wang2015.md) · [理论与文献索引](references/README.md) · [基准配置](configs/wang2015.toml)。文献基准均来自 Wang、Xiao 和 Sun，*Applied Optics* 54, 3805–3810 (2015)，DOI `10.1364/AO.54.003805`。本页的扫描点来自本地求解，未把读图值当作自算数据。

[固定高度三台阶优化实验](experiments/nsga3/README.md) · [三维对比图](experiments/nsga3/results.png) · [逐点功率](experiments/nsga3/C_band.csv)。新增 NSGA-II 宽度与长度联合搜索。B 在双槽 50 nm、三档上层厚度的 48 个采样点均达标，膜厚减小与层间槽增宽各 2 nm 时未通过消光比门槛。

## 1. 从项目根目录复算（PowerShell）

实测 Windows、工作区 CPython 3.14.7、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2；图中文字使用 Microsoft YaHei，也支持 Noto Sans CJK SC、黑体或宋体。本节中的独立计算不需要 Lumerical；第 5 节的商业求解器另需授权。

```powershell
# 新机器首次使用才创建环境：uv venv --python 3.14 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r requirements.txt
& $py src/check_baseline.py
& $py -m unittest discover -s src -v
& $py src/theory.py
& $py src/sections.py --sweep --checks
& $py src/plot_sections.py
```

- 仅跑基准和收敛性用 `src/sections.py`；`--sweep` 增加 45 个角度截面、77 个半拍长截面和 7 个课程扩展截面；`--checks` 单独使用只做 11 个附加复算点。绘制完整图组需要两项都执行。改配置后请重跑全套，避免把不同配置的旧结果混用。
- `results/theory/`：比例量 PCE 的 CSV 和二维 NPZ；`results/yee/`：本征场、收敛与扫描表；`results/preview/`：预览 PNG。这些本地文件不进 Git，也不打入提交源码包。报告引用 `report/figures/` 下的 PDF，不依赖重新求解。图中折线、坐标、文字为矢量，连续热图与场图以栅格嵌入。
- 脚本回归测试包括理想极限、硅区面积、均匀介质矩形金属波导解析解、对角对称性和四线端口简并。`check_baseline.py` 的解析值依赖文献长度，不是数值求解。

## 2. 图件与结论

| 图 | 数据来源与用途 |
| --- | --- |
| [理想 PCE 曲线](report/figures/theory-curves.pdf) | 纯理论，半拍长取文献 18.9 μm。固定半拍长，方位角 15°、30°、45° 分别给出 25%、75%、100%。 |
| [联合容差](report/figures/theory-tolerance.pdf) | 理想 ER > 20 dB；在半拍长处允许 42.1447° 至 47.8553° 之间；在 45° 处允许 17.7008 至 20.0992 μm 之间。两项误差同时存在时按二维边界判断，不能直接组成矩形。 |
| [截面与两个杂化模](report/figures/yee-sections.pdf) | 对应图 1 截面及图 2。左列为几何；右侧四幅场图**全部来自三线旋转区**，按每个模式两分量共同峰值归一化。不同模式的绝对功率不能从色标读出。 |
| [硅线高度与光轴角](report/figures/yee-angle.pdf) | 对应图 3。五组独立扫描，(a)、(b) 共用双槽 40 nm 曲线。点来自求解；连线仅用于阅读。 |
| [半拍长分布及定量对照](report/figures/yee-half-beat.pdf) | 对应图 4。左侧星号标记 180/50 nm，右侧注记为细网格值 / 论文值，单位 μm。等高线按网格节点插值。 |

### 基准点与误差

波长 1550 nm、Si/SiO₂ 折射率 3.476/1.444、单根硅线边长 180 nm，右上缺角，双槽等厚。选取两个导模，**不向本征方程输入论文的半拍长或有效折射率差**。结果见 `convergence.csv`、`checks.csv`。

| 槽厚 | 区域内最大步长 | 窗边长 | n₁ | n₂ | 本项目半拍长 (μm) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 50 nm | 6 nm | 3 μm | 1.705885 | 1.664654 | 18.79621 |
| 50 nm | 4 nm | 3 μm | 1.705379 | 1.664232 | 18.83479 |
| 50 nm | 2 nm | 3 μm | 1.704986 | 1.663910 | 18.86711 |
| 50 nm | 4 nm | 4 μm | 1.705377 | 1.664230 | 18.83475 |
| 20 nm | 6 nm | 3 μm | 1.865724 | 1.771245 | 8.20287 |
| 20 nm | 4 nm | 3 μm | 1.865150 | 1.770817 | 8.21557 |
| 20 nm | 2 nm | 3 μm | 1.864610 | 1.770449 | 8.23051 |

- 50 nm：2 nm 网格算得 Δn = 0.04107678，Lπ 比论文 18.9 μm 低约 **0.17%**。4→2 nm 引起约 0.17% 变化；保持 4 nm 网格、窗宽 3→4 μm 变化约 0.00022%。这说明该点的窗宽影响小，并不代表所有截面均达到此精度。
- 20 nm：细网格值比论文 7.9 μm 高约 **4.18%**。加密后未消除。6 nm 扫描中该槽厚下 170 nm 硅线的半拍长约 8.17 μm，甚至略短于 180 nm 点，不能宣称完全重现原文最优值。应交叉检查界面离散和边界处理，并在低谷附近细扫，不能据两点差值断定最优尺寸。
- 图 3：固定取较大有效折射率的模式。等槽时三条曲线在 h₁=180 nm 交于 45°；固定横槽 40 nm，竖槽越宽，达到 45° 的 h₁ 越低。双槽 40 nm、h₁=160/200 nm 的 2 nm 复算角分别为 68.86°/19.76°，相对 4 nm 变化均小于 0.03°。相邻高度的同序双模平均相关系数最低 0.927，交换顺序后最高 0.367；本次未发现明显换支。
- `angle_study.csv` 在双槽 50 nm 下给出了 7 组高度、场强比角、有效折射率和半拍长。它没有输出功率。改变高度会同时改变光轴和相位，不可把横截面角度直接套入理想公式当作真实 PCE。

## 3. 独立二维求解器的范围

`src/yee.py` 只针对沿 z 均匀、各向同性、无损、非磁性的介质。采用非均匀交错网格，Ex 在 x 向边、Ey 在 y 向边，介电常数按相邻单元的对偶面积加权。将麦克斯韦方程中的纵向分量用散度约束消去。记 $C=\partial_x E_y-\partial_y E_x$，离散前求解的是

$$
n_{eff}^2\mathbf E_t=\epsilon_t\mathbf E_t+k_0^{-2}\left[\nabla_t\big(\epsilon_z^{-1}\nabla_t\cdot(\epsilon_t\mathbf E_t)\big)+(-\partial_y C,\partial_x C)^T\right].
$$

采用 SciPy 稀疏移位反演，取接近折射率 2.5 对应移位的两个本征对，按有效折射率降序排列。硅线宽 250 nm、双槽 20/80 nm 的两个检查点改用高于硅折射率的移位后，结果与原扫描相符。每个截面检查导模范围、虚部和相对本征残差，不把小残差等同于小离散误差。

硅线和槽边界与网格对齐，各段单独均分，外层 SiO₂ 步长渐增至最多 60 nm。外壁用理想电导体（PEC）截断，而不是三维传播的 PML。计算角度前把边场插值至单元中心，用 $I_q=\iint n|E_q|^2\,dA$。主图采用 $\theta_W=\operatorname{atan2}(I_x,I_y)$，同时保存开方后的候选角。这是对论文式 (3) 的数值解释，非理想基底角或端口功率比。相邻截面相关性只用于模式辨认。

## 4. Lumerical 许可与求解器自检

本机 Lumerical 2025 R1 build 3999：Windows 安装级许可配置和机器环境变量有效，但启动 `lumapi` 的项目进程没有继承 `ANSYSLMD_LICENSE_FILE`。原环境下 MODE、FDTD 均在 `appOpen` 报连接失败；单独补 `ANSYSLIC_DIR` 未解决 FDTD 启动问题。只为当前进程恢复 `ANSYSLMD_LICENSE_FILE` 后，两款 CAD 和下述求解测试均通过。无需修改系统、重启许可服务或将许可地址写入仓库。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py src/probe_lumerical.py MODE --solve
& $py src/probe_lumerical.py FDTD --solve
```

- 不带 `--solve` 仅验证隐藏 CAD 和脚本通信。带此参数时，MODE 求一个矩形波导的本征模；FDTD 用本地 `fdtd-engine.exe -t 1` 运行临时三维偶极子模型并读取非零时域信号。仅验证本机 CPU 路径，不验证 MPI、GPU 或实际旋转器模型。
- 后续 `src/` 内的独立 Python 脚本应在导入 `lumapi` 前复用 `from probe_lumerical import prepare_license` 并调用 `prepare_license()`。已有进程变量优先；Windows 下缺失时依次从用户、机器环境只读加载。只在本次 Python 进程及其子进程生效，不影响父终端。安装位置不同时用 `--api` 指向对应版本的 `api/python` 目录。
- 这台机器能使用本地 4 线程引擎；6 线程启动时返回额外 HPC 许可不足。下面默认用 4 线程串行执行两次激励，无需 MPI。

## 5. MODE 验证与三维基准试算

从项目根目录运行；省略 `--api` 时按本机 `v251` 安装路径查找。以 nm 传参，`lum_geometry.py` 统一转换为 m。结果仅在本机 `results/`，包括打开即有仿真数据的工程、引擎日志、CSV、场数组。改变旋转长度或网格会生成不同的 FDTD 文件名；同名重跑会覆盖，请先备份需要保留的试验。只想重新导出已有 `.fsp` 时，加 `--read`（仍需 CAD）。

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py src/lumerical_mode.py
& $py src/project_modes.py
& $py src/screen_length.py  # 仅自编 Yee，无需 MODE
foreach ($pol in 'TE','TM') {
    & $py src/lumerical_fdtd.py --pol $pol --control --length 0
    & $py src/lumerical_fdtd.py --pol $pol --length 18900 --step 15 --dz 30
}
# 读已有 CSV 绘图，可按参数单独执行，不启动求解器
& $py src/plot_checks.py mode projection phase fdtd
```

### 5.1 截面、投影角与长度初筛

- [MODE 交叉验证](report/figures/mode-check.pdf)：2025 R1 全矢量 FDE，金属边界，3 μm 方窗，中心 480 nm 方形局部网格 6/4/2 nm，共 6 个 `.lms`，运行时保存后重新打开检查。`results/mode/slot50_dx2.lms` 的两折射率是 1.70455242、1.66359864，半拍长 18.92377 μm（+0.13%）；`slot20_dx2.lms` 对应 8.23377 μm（+4.22%）。两种算法对窄槽的结果一致，但未复现 7.9 μm；不能据此判定论文错误。
- [MODE 双模投影估计](report/figures/mode-projection.pdf)：4 nm 网格，端口与三线段使用一致的 3.0 × 3.1 μm 窗，按横场功率内积归一化。按 TE 入射端重叠幅度比定义有效角，按两次投影与中间相移计算输出比。固定长度 18.9 μm，左上硅线高 160/180/200 nm 分别得到 28.48°/44.21°/61.52°，TE 转换估计 66.82%/99.92%/62.79%。七组数据在 `results/mode/projection.csv`。不等于场强比角，不含多次反射，不能据此估计器件插损。
- [相位初筛](report/figures/phase-screen.pdf)：`results/yee/phase_screen.csv` 和 `phase_summary.csv`。对 1530–1565 nm 每隔 1 nm 重算本征值，固定理想轴角 45°，比较七个长度。6 nm 网格的优选为 18.8 μm，4 nm 网格回到 18.9 μm；效率差约 0.006 个百分点，先保留基准。该模型不能判断 IL 约束是否满足。

### 5.2 三维 FDTD（粗网格，非收敛结果）

[双输入光谱](report/figures/fdtd-pilot.pdf)。`results/fdtd/device_18900_TE_d15_z30.fsp` 和 `device_18900_TM_d15_z30.fsp` 以旋转区中点为 z 原点，界面在 ±9.45 μm；四线端口各延伸 2.4 μm 到计算窗边缘。光源在入口前 1.65 μm，输入、输出监视面各距相邻界面 0.9 μm。六面 PML，局部网格上限 15×15×30 nm，时间上限 650 fs，自动关断阈值 1e−6。`--control --length 0` 只保留 4.8 μm 四线直波导，测量面相距 1.8 μm，检查基底分离和短距离归一化，不校正长程传播损耗。

- 采用脉冲激励，恒定材料折射率，1400–1700 nm 每 5 nm 输出一次。本节基准端口使用固定的 1550 nm 模式基底；用 TE 分量占比校验 TE > 90%、TM < 10%。`incident` 为入射方向基模的 `T_forward`，不扣反射。`target`、`residual`、`reflected`、`net_flux` 均除以 `incident`；`pce` 是目标模占输出两模功率之比。直通对照中的 `target` 表示串扰。`status=2` 表示达到自动关断条件。
- 1550 nm 短直通 TE、TM 原模透射率分别为 99.9902%、99.9911%。完整器件两个方向均达到自动关断条件，以下是中心波长的粗网格结果：

| 输入→目标 | 目标模/入射 | 两模 PCE | ER（论文）/dB | IL（论文）/dB | 输出净通量/入射 |
|---|---:|---:|---:|---:|---:|
| TE→TM | 88.73% | 99.807% | 27.13（31.6） | 0.511（0.37） | 93.39% |
| TM→TE | 88.82% | 99.828% | 27.63（31.9） | 0.508（0.37） | 93.48% |

共同 ER > 20 dB 的连续合格采样点为 1480–1655 nm，跨度 175 nm，并非精确交点；未复现论文 230 nm。C 波段所测 8 个波长上，双输入最低 PCE 为 99.740%，最高 IL 为 0.536 dB，未达到项目 0.40 dB 约束。针对这些偏差做的补充对照见下节。

### 5.3 三维长度复核、监视面与网格检验

需要先完成第 5 节的基准 FDTD；全部新试验使用独立文件名，不会覆盖 18.9 μm、15 nm 横向网格的原始解。`--diagnostics` 增加两组端口监视面和三个 1550 nm 横向复场监视器。`--read` 仅重新读取已有工程；`--reproject` 自动采用只读路径。后者在内存中修改模式展开参数而不另存 CAD，不会重跑时域传播，也不改变注入场。

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($pol in 'TE','TM') {
    & $py src/lumerical_fdtd.py --length 18800 --pol $pol --diagnostics
    & $py src/lumerical_fdtd.py --length 18900 --pol $pol --reproject
    & $py src/lumerical_fdtd.py --length 18900 --step 12 --pol $pol --diagnostics
}
# 以下第一条只读 CSV/NPZ；第二条通过 CAD 回读六个已求解工程的实际网格
& $py src/validate_fdtd.py compare short power basis fine
& $py src/validate_fdtd.py mesh
```

配置见 `configs/wang2015.toml` 的 `plan.validation`。`results/fdtd/` 中 `*_diag.fsp` 保留附加监视器，主参考面在第二个界面后 0.9 μm；`*_near.csv` 和 `*_far.csv` 对应 0.3/1.5 μm，`*_diag.npz` 保存电场和实际坐标。`*_spectral.csv` 为逐波长重算模式的导出表。光谱汇总只接受 `status=2` 的结果，核对 ER 与 PCE、IL 与两模功率的一致性；缺少 C 波段采样点时停止，不用插值替代。`mesh_audit.csv` 记录不含外侧 PML 的网格、界面距最近网格线的距离和监视面位置，坐标以器件中点为零。

| 固定 1550 nm 端口基，15×15×30 nm 上限 | C 波段最低 PCE | 最低 ER | 最高 IL | ER > 20 dB 合格采样点 | 阈值插值宽度 |
|---|---:|---:|---:|---|---:|
| 18.9 μm 基准 | 99.7402% | 25.84 dB | 0.5356 dB | 1480–1655 nm | 约 179.6 nm |
| 18.8 μm 候选 | 99.6567% | 24.63 dB | 0.5351 dB | 1485–1650 nm | 约 167.5 nm |

- [三维长度复核](report/figures/fdtd-length.pdf)：每个长度取 8 个波长 × 2 种输入。最差工况均为 TE / 1530 nm。缩短 100 nm 使最低 PCE 下降 0.0834 个百分点，两种长度均不满足 0.40 dB 上限。只复核了七个初筛长度中的两个，不外推到未算的候选。阈值插值在每种输入包含 1550 nm 的连续合格段两侧分别按 ER（dB）线性插值，再取交集；超出扫描区的边界不外推。
- [短器件沿程场](report/figures/fdtd-fields-18800-TE-d15.pdf)：三线区内部距入口 0.149、9.415、18.651 μm。非均匀网格上积分的 `|Ey|²` 占横向电场模平方的比例分别为 3.99%、48.96%、95.99%。这是场分量占比，不是模式功率或端口 PCE。
- [功率口径和反射](report/figures/fdtd-power.pdf)：1550 nm 基准 TE 入射时，输出净通量与入射功率比换算为 0.297 dB，前向两模之和给出 0.511 dB。仍按后者判断约束。18.8 μm 器件在 3 个输出面上的 IL 极差为 0.0093 dB（TE）和 0.0105 dB（TM），明显大于设计波长上改变长度的差异（约 0.00016 dB）。该极差是位置敏感性，不是误差置信区间。
- [逐波长模式展开](report/figures/fdtd-basis.pdf)：同一组 18.9 μm 基准场在 61 个波长分别投影后，设计点不变，共同达标采样范围变为 1480–1660 nm，插值带宽约 181.4 nm。C 波段最低 PCE 为 99.7385%，最大 IL 为 0.5269 dB。重算的是两端模式，不是光源或材料色散；没有用这组结果与 18.8 μm 的固定基底结果直接比较。
- [双输入横向网格复核](report/figures/fdtd-grid.pdf)：保持 18.9 μm、30 nm 纵向步长及固定端口基底。横向上限 15 → 12 nm 时，设计点 ER 从 27.13/27.63 变为 33.50/35.50 dB，IL 从 0.5108/0.5075 变为 0.5059/0.5033 dB（TE/TM）。共同合格采样范围变为 1465–1675 nm，阈值插值宽度约 216.3 nm。C 波段内最低 PCE 为 99.9273%，最大 IL 为 0.5312 dB。见 `xy_center.csv` 和 `xy_comparison.csv`。只有两档横向网格，尚不能宣称网格收敛。
- 基准长度下的 [TE 沿程场](report/figures/fdtd-fields-18900-TE-d12.pdf)和 [TM 沿程场](report/figures/fdtd-fields-18900-TM-d12.pdf)：加密后距入口 0.15、9.45、18.75 μm 处的横向电场 y 分量积分占比分别为 4.05%、51.38%、96.13% 和 95.94%、48.58%、3.84%。这是场分量占比，不能作为端口 PCE。

### 5.4 单台阶过渡：MODE 筛选与 FDTD 独立复核

本项目在原四线端口与三线区之间各插入 1.5 μm 过渡段。右上方硅线的内角固定为 `(25, 230) nm`，边长为 `a`。两个端口不变，三线段长 `Lc`，**总长度 `L = Lc + 3 μm`**，光源与监视器距离以过渡段外界面为准。结构动机参考 Zhang 等水平狭缝波导中的渐变过渡（*Applied Physics Letters* 101, 021105, 2012，DOI `10.1063/1.4734640`），本项目提出的离散台阶不是该文的渐变结构，也不属于 Wang 等的原设计。

```powershell
$py = '.\.venv\Scripts\python.exe'
# MODE：先求 4 / 6 nm 两档横向网格，每档 8 个波长 × 8 个截面
& $py src/screen_transition.py
# 可选：--read 只从 NPZ 重算排名。--dense 则在选型后重新调用 MODE 细查 36 个波长
& $py src/screen_transition.py --dense
& $py src/plot_transition.py
# FDTD：以下是本次筛选输出的实际尺寸。改配置后先重新选型，再传入总长度和边长
foreach ($pol in 'TE','TM') {
    & $py src/lumerical_fdtd.py --length 19700 --corner 135 --pol $pol
    & $py src/lumerical_fdtd.py --length 19700 --corner 135 --pol $pol --reproject
}
# 需要第 5.3 节各对照工程。只比较 CSV 可去掉 --mesh，不再启动 FDTD CAD
& $py src/plot_transition.py --fdtd --spectral --mesh
```

- [截面和尺寸](report/figures/step-sections.pdf)与[186 组候选的双模初筛](report/figures/step-screen.pdf)：扫描 6 个边长 × 31 个中央段长度。各尺寸在两档网格、两种输入和 8 个波长上取最差值；先筛估计 IL ≤ 0.40 dB，再最大化最低 PCE。保留每档网格的 `steps_d*.npz`（折射率、复重叠矩阵）及 `steps_d*.csv`；联合排名见 `results/mode/steps_joint.csv`。两次传播相位同号，投影矩阵在后半段取共轭转置；只保留两个前向模，不是完整的多模散射求解。
- 入选的 `a = 135 nm, Lc = 16.7 μm` 对应 `L = 19.7 μm`，比基准长 0.8 μm。双模模型的最低 PCE 为 99.9592%，最大估计 IL 为 0.2613 dB；同模型下基准为 99.9043%、0.4578 dB。`a = 120 nm, Lc = 16.1 μm` 估计插损更低（0.2586 dB），但最低 PCE 略低（99.9552%）。仅按预定 PCE 优先规则选择一组做三维检验，不据此宣称唯一最优。
- `--corner` 默认 0，表示原突变结构。台阶工程用独立后缀 `_a135_t1500`，读回时核对两段实际尺寸与位置，比较时用同一 15×15×30 nm 局部上限、固定 1550 nm 模式及相同的端口功率定义。`results/fdtd/step_comparison.csv` 为两种结构的双输入汇总，`mesh_audit_steps.csv` 为 8 个工程的实际网格记录。

- 独立的 4 nm MODE 检查 `steps_dense_d4.csv` 覆盖 1530–1565 nm 共 36 点。入选方案在该网格上的最低 PCE 为 99.9599%，最大估计 IL 为 0.2613 dB，与 4 nm 网格的八点估计一致。这不是三维全带验证。
- [三维 FDTD 对照](report/figures/step-fdtd.pdf)：固定端口模场，C 波段八个波长双输入的最低 PCE 由 99.7402% 升至 99.8399%，最大 IL 由 0.5356 降至 0.2233 dB。共同达标采样范围从 1480–1655 变为 1470–1670 nm，插值带宽从 179.6 增至 200.9 nm。以上为 15 nm 结果；12 nm 同档对照见第 5.5 节。

- `--spectral` 再按逐波长端口模场对比两种器件，所用工程和注入场不变。`step_basis_comparison.csv` 显示双输入最低 PCE 从 99.7385% 变为 99.8398%，最高 IL 从 0.5269 降至 0.2214 dB，插值带宽从 181.4 增至 202.0 nm。未将两种模式展开方式当成独立仿真样本。

### 5.5 加密网格复核和尺寸偏差

固定第 5.4 节选定的尺寸，不用新数据重新选型。需要前两节的基准工程、台阶粗网格工程和 MODE 初筛数据。

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($pol in 'TE','TM') {
    & $py src/lumerical_fdtd.py --length 19700 --corner 135 --pol $pol --step 12
}
# --fine 读取两档固定模场的 CSV；--mesh 另外调用 CAD 核验 10 个工程
& $py src/plot_transition.py --fine --mesh
# MODE：独立求解两档网格、每档八个波长的端口截面、三线截面和七个台阶截面
& $py src/transition_tolerance.py
# 已有 tolerance_d*.npz 和 steps_d*.csv 时，离线重绘及核对零偏差结果
& $py src/transition_tolerance.py --read
```

- [横向网格复核](report/figures/step-grid.pdf)：`results/fdtd/step_grid.csv` 为各结构独立取极值的结果，`step_grid_center.csv` 为设计点，`step_grid_gain.csv` 是同网格、同输入、同波长配对相减。正值表示 PCE 上升或 IL 降低。`mesh_audit_steps_fine.csv` 保存实际网格、界面至最近网格线的距离和端口位置。两档网格都使用固定 1550 nm 端口模场，不与逐波长重投影混排。
- 12 nm 网格下，C 波段八点双输入最低 PCE 从 99.9273% 升至 99.9747%，最大 IL 从 0.5312 降至 0.2233 dB；最差点均为 1530 nm、TE。共同合格采样范围从 1465–1675 扩展至 1455–1685 nm，插值宽度从 216.3 变为 236.6 nm。两档网格合计 32 对结果均为台阶 PCE 更高、IL 更低，但台阶自身的带宽估计随网格改变约 35.7 nm，不能宣称带宽已收敛或已超越论文。
- [联合偏差](report/figures/step-tolerance.pdf)：`[plan.tolerance]` 规定台阶边长偏差 ±15 nm（步长 5 nm），中央段长度偏差 ±300 nm（步长 100 nm）。两端宽高同步变化、内角不动；两端过渡段长度不变，总长随中央段变化。`results/mode/tolerance_samples.csv` 记录 49 × 2 网格 × 8 波长 × 2 输入，`tolerance_joint.csv` 分别保留 PCE、IL 最差工况，`tolerance_phase.csv` 用 1550 nm 折射率差估算保持标称相位所需的长度改变量，超出扫描范围时不外推效率。
- 49 组双模估计均满足 ER > 20 dB 且 IL ≤ 0.40 dB，另要求 PCE ≥ 99.9% 时为 16 组。最差组合为边长 +15 nm、长度 −300 nm，最低 PCE 99.2081%，最大估计 IL 0.2882 dB。边长 +5 nm 时，4 nm 网格预测补偿长度约 +217 nm，联合扫描最佳采样点为 +200 nm。标称零偏差结果与原筛选逐网格核对，未重新选型。这不是 49 次 FDTD，也不能推断加工良率。

## 6. 报告与源码包

报告只维护 LaTeX。Windows 需要宋体、黑体、华文中宋及 Times New Roman。正文和图表随仓库提供，不需要重新求解即可编译。使用 TeX Live 2026 的 `latexmk -xelatex` 编译，自动处理 BibTeX 和交叉引用。

**VS Code / LaTeX Workshop**：打开整个仓库文件夹。选中 `report/main.tex`、`slides/defense.tex` 或对应的 `.tex` 子文件，按 `Ctrl+Alt+B` 编译、`Ctrl+Alt+V` 预览。子文件首行的 `% !TEX root` 指向各自主文件。不要在日志面板调用插件编译；此时可直接按 `Ctrl+Shift+B` 选择报告或答辩。PDF 与主文件同目录。

工作区的 `.vscode/settings.json` 和 `.vscode/tasks.json` 直接调用 `D:/texlive/2026/bin/windows/latexmk.exe`，换安装位置时同步更新两处。命令行等效操作如下：

```powershell
cd report
& "D:/texlive/2026/bin/windows/latexmk.exe" -xelatex -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error main.tex
cd ..
New-Item -ItemType Directory -Force results | Out-Null
# 报告单独存档，附源码、图件和 PDF；不把它放进仿真源码包
git archive --format=zip -o results/rotator-report.zip HEAD report
# 仅打包已提交的仿真源码、配置、依赖和运行说明；不含 results/ 和报告图件
git archive --format=zip -o results/rotator-source.zip HEAD src configs requirements.txt README.md
```

提交前保留以下人工核实环节：

- [报告封面](report/sections/front.tex)：按实际人数填写组长、组员的班级、姓名和学号，以及指导教师、提交日期，去掉“阶段稿”。
- [成员贡献、大作业感受与致谢](report/sections/conclusion.tex)：由每位成员补充实际分工、个人收获和感想，核实致谢内容。改动后重新编译，复查目录、页码与分章分页。
- 用定稿 PDF 打印纸质报告。由用户自行转换并核对课程要求的 Word 版，尤其检查公式、图表、字体和分页；构建流程不做转换。

## 7. LaTeX Beamer 答辩

[放映 PDF](slides/defense.pdf) · [正片源稿](slides/defense.tex) · [备用页源稿](slides/backup.tex) · [三级与工艺问答](slides/process.tex) · [逐页讲稿与 14 个追问](slides/defense-notes.md)。

- 16:9 放映，第 1–8 页为 5 分钟汇报，讲完停在第 8 页。点击结论页下方的主题可进入第 9–14 页，答完点击“返回结论”。时间为排练目标。在 `defense.tex` 的 `\author{汇报人：待填写}` 中填入 1–2 位主讲人，重新编译后进行计时排练。
- 在 `slides/` 编译，直接引用 `../report/figures/` 的 PDF 图件，不依赖本地仿真结果或 PowerPoint。使用 TeX Live 2026 和微软雅黑。没有微软雅黑时源稿改用 Fandol 黑体，字宽可能不同，需复查分页及换行。
- 直接使用 `slides/defense.pdf` 作为答辩 PPT，无需转换为 PowerPoint 文件。

```powershell
cd slides
& "D:/texlive/2026/bin/windows/latexmk.exe" -xelatex -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error defense.tex
cd ..
# 单独打包已提交的答辩文件与引用图件，保持相对路径。不要并入仿真源码包。
$figs = 'yee-sections','mode-projection','fdtd-fields-18900-TE-d12','step-sections','step-grid','step-tolerance','step-screen','fdtd-fields-18900-TM-d12'
$paths = $figs | ForEach-Object { "report/figures/$_.pdf" }
New-Item -ItemType Directory -Force results | Out-Null
git archive --format=zip -o results/rotator-beamer.zip HEAD slides $paths
```
