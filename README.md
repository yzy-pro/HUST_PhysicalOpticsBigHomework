# 集成偏振旋转器｜从双模干涉到二维本征模

**已完成：** 理论角度/长度扫描、四线与三线截面、二维杂化模式及 Wang 2015 图 3–4 的参数扫描。**尚未完成：** 三维器件传播、端口 PCE/ER/IL、带宽和独立长度优化。不能用下述二维结果代替这些测量。

参考：[论文逐页笔记与复现计划](references/Wang2015.md) · [理论与文献索引](references/README.md) · [基准配置](configs/wang2015.toml)。文献基准均来自 Wang、Xiao 和 Sun，*Applied Optics* 54, 3805–3810 (2015)，DOI `10.1364/AO.54.003805`。本页的扫描点来自本地求解，未把读图值当作自算数据。

## 1. 从项目根目录复算（PowerShell）

实测 Windows、工作区 CPython 3.14.7、NumPy 2.5.5、SciPy 1.18.1、Matplotlib 3.11.2；图中文字使用 Microsoft YaHei，也支持 Noto Sans CJK SC、黑体或宋体。全部数值计算不需要 Lumerical。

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
- 接下来用 MODE 交叉核对两个槽厚，再用直通四线控制组校准端口，最后验证三维双输入传播。许可自检成功不代表器件性能已复现。
