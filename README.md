# 无人机影像拼接 · UAV Image Stitching

[English](README.en.md) · [快速运行](#快速运行) · [投影原理](docs/algorithms.md) · [新平实验](docs/layered_projection.md) · [双目配准](README.en.md#run-the-visual-graph-algorithm)

同一栋楼，屋顶已经对齐，窗框为什么还会断开？从不同位置拍摄时，屋顶、墙面和地面的视差各不相同。这个项目用重叠航片估计地形，在接缝附近检验其他投影能否让两张照片对得更准。

![新平航拍实拍对照。左图窗框在屋檐旁错开，右图采用局部深度后窗框接续，横向屋脊略弯。](results/xinping/upper.png)

**新平，70 张单相机航片。** 左图用自适应地形，右图在楼房附近加入多深度局部投影。沿白色横向屋脊向右看，窗框接上了，屋脊也出现了轻微弯曲。[看下端接缝](results/xinping/lower_edges.png) · [看整栋楼的改动范围](results/xinping/whole.png)

## 快速运行

使用 Python 3.10 或更高版本，在仓库根目录安装。请自备照片，每次运行使用新的输出目录。

```sh
python -m pip install -e ".[seams,test]"
```

### 单相机近垂直航拍

把同一相机、同一分辨率、重叠充分的照片放在 `data/flight/`。先生成地形版，再按需依次运行后两步。三版结果可以并排检查。

```sh
python -m stereo_uav.relief --input data/flight --output outputs/terrain
python -m stereo_uav.relief.mosaic outputs/terrain outputs/adaptive/mosaic --adaptive consistent
python -m stereo_uav.relief.layered outputs/adaptive/mosaic outputs/layered
```

每版的 `mosaic/mosaic.png` 是拼接图，`mosaic/mask.png` 标出覆盖范围。请保留原片和前序目录，后续渲染依赖其中的路径和缓存。

### 同步双目或二维拼接

双目照片分别放入 `data/left/` 和 `data/right/`，用相同的数字帧号配对，例如 `000001.png`。按输入类型任选一条。

```sh
python -m stereo_uav.quality --left data/left --right data/right --output outputs/stereo
python -m stereo_uav.quality --input data/flight --output outputs/mesh
```

[二维网格流程](docs/quality.md)支持单路和双目输入。原有的[增量视觉图与分块相似变换](docs/algorithms.md)也保留了独立入口。上面的多深度实验使用单相机多视角数据。

## 程序怎样决定是否换投影

1. **先求地形。** [地形版](docs/relief.md)从多张照片追踪同一特征，联合估计相机和三维点，再扫描相对高度。每个画布位置有一个可回退的高度。
2. **用邻近点检验局部平面。** [自适应版](docs/adaptive_projection.md)轮流拿掉一个训练点，用其余点拟合平面，再预测拿掉的点在另一张照片上的位置。只有预测比地形更准、附近也有足够支持时，局部平面才会改变采样位置。
3. **在高处比较多个深度。** [多深度版](docs/layered_projection.md)检查相邻视角能否确认同一高度，再试算局部深度和屋面两种投影。若采样越界、网格翻折、面积变化过大，或原接缝附近的平均色差降幅不足 10%，就放弃该候选。选定新投影后仅在局部重选接缝。

新平实验检查了四对照片。两对采用局部深度，一对改善不足，一对越界。后两对保留自适应地形。[查看逐对决策和拒绝原因](results/xinping/decisions.json)

## 怎样读实验结果

同一航次预留了 2,933 条轨迹，共做 12,700 次像点预测。表中误差按原图像素计算。

| 表面模型 | 预测误差中位数 | 第 95 百分位 | 超过 20 像素的次数 |
|---|---:|---:|---:|
| 平滑地形 | 2.60 | 58.79 | 1,157 |
| 自适应地形 | 1.55 | 58.72 | 1,096 |
| 加入多深度预测 | 1.47 | 22.47 | 726 |

**预测误差与成图错位要分开看。** 在实际改变投影的两对照片中，33 对受影响的留出匹配里，21 对改善、12 对恶化，两组的高分位错位都有增加。覆盖掩膜保持一致。阈值在这次航拍上选取，尚未跨航次验证。输出使用相对坐标，没有地理坐标系或米制高程。

[自适应统计](results/xinping/adaptive.json) · [多深度统计](results/xinping/layered.json) · [评估方法与限制](docs/layered_projection.md) · [历史双目实验](results/visual_graph/implementation_report.md)

## 开发与引用

运行 `python -m pytest -q` 检查数值计算、配准、投影选择和渲染。原始照片与运行缓存不随仓库分发。

[代码目录](docs/repository_layout.md) · [双目方法来源及引用范围](docs/references.md) · [BibTeX](references.bib) · [早期重构验证](docs/validation.md)
