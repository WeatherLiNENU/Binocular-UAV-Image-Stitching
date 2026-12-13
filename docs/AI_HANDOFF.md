# UAV 航拍拼接交接记录

更新于 2026-12-13。工作区 `D:\UAV_improve`，Windows PowerShell。和用户用中文沟通。

## 1. 从这里接着做

用户要求纯视觉拼接，**先保证拼接效果，再考虑效率**。算法不限，可在指定环境里安装依赖。用户最近提出给不同三维网格配置不同的单应矩阵 $H$，再根据几何不确定性决定哪些地方做三维投影、哪些地方保留原始视角。用户重视数学推导，也会放大实拍图检查屋脊、窗框、道路和田垄。

现有推荐图由 `stereo_uav.relief` 生成。局部 $H$ 和风险判断已经在留出轨迹上做过实验，**还没有接入整幅图的渲染**。下一步最有价值的工作是保留现有成图作对照，先在操场旁长楼上做一次按区域切换投影模式的实图实验。若新会话只问原理，先回答问题，按用户最新指令决定是否改代码。

先看 [新旧成图对比](../outputs/deliver/xinping_relief/viewer/index.html) 的“长楼中段”和 [局部网格风险图](../outputs/xinping_mesh_risk/risk.html)。前者对比二维网格版和当前地形投影版，后者展示单对照片的诊断。两页都能在本机浏览器直接打开。风险图引用原片的本机路径，找不到原片时可看[静态截图](../outputs/xinping_mesh_risk/map.png)。

**本地文件比远端新。** [原仓库](https://github.com/WeatherLiNENU/Binocular-UAV-Image-Stitching) 在交接时为 `main`，HEAD `5e4a8fb`。`quality/`、`relief/`、相应测试、工具和文档有未提交内容。`outputs/` 被 Git 忽略，最新实验脚本也在里面。只看 `git diff` 或重新克隆都会漏文件。不要清理工作区或覆盖既有成果。用户未要求提交、推送或上传航片。

## 2. 文件和环境

| 项目 | 位置或用途 |
|---|---|
| Python | `D:\Anaconda\envs\eloftr_demo\python.exe`。已安装项目和 PyMaxflow |
| 原片 | `D:\DJI_202607311510_023_新平\DJI_202607311510_023_新平`，70 张 5280 × 3956 的同相机 JPG |
| 当前成图 | [高清 PNG](../outputs/deliver/xinping_relief/mosaic/mosaic.png)、[小图](../outputs/deliver/xinping_relief/mosaic/overview.jpg)、[覆盖掩膜](../outputs/deliver/xinping_relief/mosaic/mask.png)、[相对高度图](../outputs/deliver/xinping_relief/height.png) |
| 计算缓存 | `outputs/deliver/xinping_relief/` 下的 `tracks.npz`、`bundle.npz`、`surface.npz`、`heldout.npz`。前两份足够复跑网格实验 |
| 上一版 | `outputs/deliver/xinping70/optimized/`。其父目录是 `--reference` 参数，保留 `report.json` 和 `component_000/geometry.npz` |
| 最新实验 | [probe.py](../outputs/xinping_mesh_risk/probe.py)、[choose.py](../outputs/xinping_mesh_risk/choose.py)、[view.py](../outputs/xinping_mesh_risk/view.py)、[交互页模板](../outputs/xinping_mesh_risk/risk_template.html) |
| 证据 | [投影误差](../outputs/deliver/xinping_relief/evaluation.json)、[接缝统计](../outputs/deliver/xinping_relief/mosaic/seams.json)、[计时与校验](../outputs/deliver/xinping_relief/verification.json)、[风险分组](../outputs/xinping_mesh_risk/summary.json)、[选图对照](../outputs/xinping_mesh_risk/selection.json) |
| 详细说明 | [地形版公式和复跑命令](relief.md)、[二维网格与双目流程](quality.md) |

本地备份 `outputs/UAV_handoff_20261213.zip` 收录代码、测试、文档、风险实验脚本和关键统计。没有原始照片、大图、相机求解缓存或 Git 历史。换机器需另行保留数据，恢复后留意 `tracks.npz` 和旧版 `report.json` 内的绝对路径。原工作区可直接使用。

## 3. 最快复跑办法

在项目根目录依次执行。首次接手可先复跑风险实验，不必重新提取特征。脚本会把结果写回自身所在目录，下面先复制到新的同级目录，避免改动交付结果。

```powershell
Set-Location -LiteralPath 'D:\UAV_improve'
$py = 'D:\Anaconda\envs\eloftr_demo\python.exe'
$env:PYTHONPATH = 'src'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$run = 'outputs/deliver/xinping_relief'
$prev = 'outputs/xinping_mesh_risk'
$work = 'outputs/handoff_check_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
New-Item -ItemType Directory -Path $work | Out-Null
foreach ($name in 'probe.py','choose.py','view.py','risk_template.html') {
    Copy-Item -LiteralPath "$prev/$name" -Destination $work
}
& $py "$work/probe.py" $run
& $py "$work/choose.py" $run
& $py "$work/view.py"
& $py -m pytest -q
```

交接时在新目录复跑过。`summary.json`、`selection.json` 和 `risk.html` 与原件 SHA-256 一致。项目测试 43 项通过，有一条 anyio 的 pytest 弃用警告。测试套件没有自动覆盖 `outputs` 里的原型，需单独执行上述脚本。`view.py` 只重绘本航次示例，模板中的统计表和示例相机编号固定，换数据或改规则后应从新 JSON 生成表格。

若要重跑当前完整成图，沿用上面的环境变量和解释器，输出到新目录。没有二维参考结果时，去掉 `--reference`。换航次时去掉新平特有的 `--regions`。

```powershell
$img = 'D:\DJI_202607311510_023_新平\DJI_202607311510_023_新平'
$new = 'outputs/relief_' + (Get-Date -Format 'yyyyMMdd_HHmmss')
& $py -m stereo_uav.relief --input $img --output $new --reference outputs/deliver/xinping70 --regions docs/xinping_regions.json
```

## 4. 当前成图如何生成

- [quality/mesh.py](../src/stereo_uav/quality/mesh.py) 是上一版。每张照片用一个全局单应矩阵加 7 × 9 网格的双线性残余位移。最早的 `visual_graph` 和 `backbone` 两套双目代码也保留着。
- [relief/tracks.py](../src/stereo_uav/relief/tracks.py) 用 RootSIFT、图像检索、双向匹配构建 14,669 条多视角轨迹，种子 827 按整条轨迹留出 2,933 条。文件名仅用于排序与相邻候选。只用像素求解，不读 GPS、RTK、IMU、EXIF 朝向或标称焦距。
- [bundle.py](../src/stereo_uav/relief/bundle.py) 用解析雅可比、鲁棒损失和 Schur 补做光束法平差。$R_i$ 从世界转到相机，$C_i$ 为相机中心，世界 $Z$ 向下，像点先减去图像中心再除以长边 $L$。近垂直视角存在焦距与深度耦合，固定 $f/L=0.75$。高度是相对量，成图没有地理坐标或测绘精度保证。
- [surface.py](../src/stereo_uav/relief/surface.py) 扫描 98 个候选高度。[terrain.py](../src/stereo_uav/relief/terrain.py) 拟合平滑地形。直接用原始高度场投影会拉伸长楼背后的地面。平滑后地面较自然，高楼仍有视差。
- [mosaic.py](../src/stereo_uav/relief/mosaic.py) 中 `scene` 读取地形，`sampled` 计算画布到原片的反向映射，`prefer_single_view` 给狭长高处的中段增加同图偏好。[seams.py](../src/stereo_uav/relief/seams.py) 和 `refine` 做 20 像素粗选、5 像素细选。`full_resolution` 从原片重采样。单纯加大选缝惩罚曾造成重复屋顶。
- [evaluate.py](../src/stereo_uav/relief/evaluate.py) 测留出预测，[audit.py](../src/stereo_uav/relief/audit.py) 测接缝色差。修改几何后，粗选、细选、全分辨率渲染和审计都要使用同一套映射。

70 张照片参加求解，47 张最终供图。成图 12,190 × 15,100，覆盖 155,800,431 像素，掩膜无封闭黑洞。本机 CPU 优化后出图 103.10 秒，连验证 109.08 秒。并发取样前后 PNG、掩膜和两级标签哈希一致。单次计时仅作参考，当前渲染器任一边达到 32,767 像素会停止。

12,700 次留出预测中，二维版、当前地形投影、逐点三维预测的误差中位数分别为 5.56、2.60、0.96 原图像素。逐点三维预测允许其余视角单独估计点高，**0.96 不能当作成图精度**。相对高处的地形投影中位误差从二维版 176.93 升至 203.01 像素。接缝颜色通道平均绝对差的中位数从 19 降至 8，反映选缝效果，两版走线不同。

## 5. 最新局部 H 实验的结论

`probe.py` 对每张来源照片各自构网。取该相机观测到的稳定训练三维点，投到去畸变的归一化像平面做 Delaunay 三角剖分。三角形内逆深度 $1/Z_s$ 按重心坐标插值，再投到目标相机并加回畸变。这与相应平面诱导的局部 $H$ 等价。每个来源视角有自己的三角网，尚未构建共享的世界网格或遮挡判定。

每个三角形取重心和三个内部探针，随机保留 70% 的训练支撑点重建 16 次。用逆深度偏差的 90 分位扰动投影，取探针最大像素位移作为稳定性分数。各探针至少需 12 次有效支撑。它度量支撑点变化的影响，未计算完整协方差。`choose.py` 另算一致性分数，即将同一个来源点投到来源和目标以外的已知视角，取残差中位数。两项通过线都暂取 3 个原图像素。

先按相机中心距离选取同一轨迹上最近的其他视角。12,700 次目标预测中，201 次无法投影，204 次支撑不足。其余 12,295 次的实测结果如下。

| 稳定性 | 多视角一致性 | 次数 | 误差 P95 像素 | 超过 20 像素 |
|---|---|---:|---:|---:|
| 通过 | 通过 | 7,605 | 2.26 | 12 次，0.16% |
| 通过 | 未过 | 1,000 | 13.11 | 33 次，3.30% |
| 未过 | 通过 | 1,560 | 3.78 | 11 次，0.71% |
| 未过 | 未过 | 2,130 | 44.89 | 276 次，12.96% |

再枚举同一留出轨迹的 55,422 个有向来源与目标组合。只在最近来源未过线且另有过线候选时换图。在共同能投影的 12,499 次上，错位超过 20 像素的次数为最近来源 **343**、只看稳定性 **345**、只看一致性 **305**、两项联合 **332**。仅看稳定性修正 20 次却新增 22 次。一致性单项在此对照中最好，联合规则适合继续研究保守筛选。

联合选择后，若仅保留两项都通过的 8,643 次，18 次超过 20 像素。另有 3,901 次可投影却未通过，156 次无投影。不能把筛选后的低错误率外推到全图。这些是点级跨视角预测，使用已知轨迹的可见相机列表，与第 4 节的多视角均值预测口径不同。每条长轨迹会贡献多次预测。结果来自同一航次，尚无跨航次泛化证据。

## 6. 建议的下一次实验

1. 先在 `src/stereo_uav/relief/` 旁或其中新增可选实验模块，迁移并测试有用的原型。沿用现有相机和轨迹缓存，保留 `relief` 默认路径作对照。长楼示例来源相机索引 11，目标 10 和 9，均从零开始。
2. 把单对照片的风险转换到统一输出画布。候选三角面需要判断可见性、正深度、翻折和越界。屋檐与地面跨越深度断层时切开网格。同一连续表面可以共享顶点。一个来源像点投到另一个视角的 $H$ 不能直接当作画布到来源图的逆映射。
3. 先比较两种模式。几何可靠区用局部三维平面投影，高风险或缺少支撑的区块用现有平滑地形和单一原片保护完整结构。再单独测试中等风险区的受限残余形变。让相邻区域的选图和边界协调，避免直接混合不同视角造成重影。
4. 点级一致性依赖同名点。落地时用训练轨迹内部交叉验证或邻域证据，给无纹理区明确回退路径。保留外部检查集，不用目标像点真值选模式。比较最近来源、只看一致性、只看稳定性、联合策略，分别报告覆盖率、拒绝率、P95、大错位、接缝色差和耗时。
5. 输出同尺度局部对照与接缝叠图，检查长楼校徽、上下两端窗框、跑道弧线、十字路口和田垄。检查重复、拉伸、黑洞与断线。确认没有用减少覆盖换取低误差，再评估速度。向用户区分已跑出的图、点级实验、尚未实现的设想。
