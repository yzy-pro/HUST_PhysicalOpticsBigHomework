# 集成偏振旋转器｜双模干涉、截面复现与三维传播

[LaTeX 阶段报告](report/main.pdf) · [主文件](report/main.tex) · [仿真配置](configs/wang2015.toml)。已完成双模理论、自编 Yee 与 MODE 截面对照、高度投影扫描、三维 FDTD 双输入粗网格试算及长度初筛。尚不能宣称达成论文带宽或完成插损约束下的优化。

参考：[论文逐页笔记与复现计划](references/Wang2015.md) · [理论与文献索引](references/README.md) · [基准配置](configs/wang2015.toml)。文献基准均来自 Wang、Xiao 和 Sun，*Applied Optics* 54, 3805–3810 (2015)，DOI `10.1364/AO.54.003805`。本页的扫描点来自本地求解，未把读图值当作自算数据。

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

- 采用脉冲激励，恒定材料折射率，1400–1700 nm 每 5 nm 输出一次。端口仅使用 1550 nm 的模式基底；用 TE 分量占比校验 TE > 90%、TM < 10%。`incident` 为入射方向基模的 `T_forward`，不扣反射。`target`、`residual`、`reflected`、`net_flux` 均除以 `incident`；`pce` 是目标模占输出两模功率之比。直通对照中的 `target` 表示串扰。`status=2` 表示达到自动关断条件。
- 1550 nm 短直通 TE、TM 原模透射率分别为 99.9902%、99.9911%。完整器件两个方向均达到自动关断条件，以下是中心波长的粗网格结果：

| 输入→目标 | 目标模/入射 | 两模 PCE | ER（论文）/dB | IL（论文）/dB | 输出净通量/入射 |
|---|---:|---:|---:|---:|---:|
| TE→TM | 88.73% | 99.807% | 27.13（31.6） | 0.511（0.37） | 93.39% |
| TM→TE | 88.82% | 99.828% | 27.63（31.9） | 0.508（0.37） | 93.48% |

共同 ER > 20 dB 的连续合格采样点为 1480–1655 nm，跨度 175 nm，并非精确交点；未复现论文 230 nm。C 波段所测 8 个波长上，双输入最低 PCE 为 99.740%，最高 IL 为 0.536 dB，未达到项目 0.40 dB 约束。下一步在 1550 nm 检查网格及监视面敏感性，改进宽带展开基底，再同网格复算 18.8 μm 与 18.9 μm。不能将相位初筛当成已完成的器件优化。

## 6. 阶段报告与源码包

报告只维护 LaTeX。Windows 需要宋体、黑体、华文中宋及 Times New Roman。正文和图表随仓库提供，不需要重新求解即可编译。本机未检测到 TeX Live，使用 Tectonic 0.17.0（含 BibTeX）编译；首次使用可能需要下载宏包。

```powershell
cd report
& "$HOME/.local/bin/tectonic.exe" --keep-logs --keep-intermediates main.tex
# 如已安装完整 TeX Live，也可用 latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
cd ..
# 仅打包已提交的仿真源码、配置、依赖和运行说明；不含 results/ 和报告图件
git archive --format=zip -o results/rotator-source.zip HEAD src configs requirements.txt README.md
```

封面信息、成员贡献与个人感想需本人补充，报告仍为阶段稿。定稿后由用户自行转换为课程要求的 Word 版，不在构建流程中自动转换。
