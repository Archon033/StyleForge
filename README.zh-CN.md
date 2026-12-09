# StyleForge

> 把任意照片变成一幅画：Gatys 方法的神经风格迁移（VGG19-BN 提特征、LBFGS 优化输出图、Gram 矩阵算风格损失），带 PyQt5 界面与批量命令行。

中文 | [English](README.md)

![界面截图](UI.png)

## 功能

选一张内容图和一张风格图，程序会优化出一张保留内容构图、吸收风格笔触的新图。界面里有实时进度条；命令行则支持一次把多张内容图与多张风格图两两组合跑完。

## 方法

| 环节 | 实现 |
| --- | --- |
| 特征提取 | `vgg19_bn` 预训练权重，只用 `.features`，参数冻结；老版本 torchvision 自动回退到 `pretrained=True` |
| 风格层 | `{1, 6, 11, 20, 29}`，即 conv1_1 到 conv5_1，各算 Gram 矩阵后与风格图做 MSE |
| 内容层 | `{21, 30}`，即 conv4_2 与 conv5_2，与内容图做 MSE |
| 优化器 | `LBFGS`，优化对象是输出图本身（不是网络权重），默认 700 步 |
| 损失 | `α · 内容 + β · 风格 + tv_weight · TV`，初始 α=1、β=1e9 |
| 动态权重 | 每 100 步 α ×= 0.8、β ×= 1.5，让结果从内容逐步偏向风格 |
| 平滑 | 全变分损失（1e-6，按最长边归一化）+ 保存前做 `GaussianBlur(3, 0.5)` |
| 分辨率 | 长边上限由 `auto_max_size()` 按机器决定（见下节）；等比缩放，小图不放大 |

层选择不是随手定的：`aa.py` 里保留了做对比实验时注释掉的几组配置（`A1`–`A3` 单层/双层/三层浅层，`B1`–`B3` 深层），当前启用的是那几组对比里效果最好的一组。

## 分辨率按实际机器决定

基于优化的迁移，耗时大致与像素数成正比，所以长边上限不再写死 400 px，而是按硬件取默认值：

| 环境 | 长边上限 |
| --- | --- |
| 纯 CPU | 320 px |
| GPU 空闲显存 ≥ 3 GB | 640 px |
| GPU 空闲显存 ≥ 5 GB | 768 px |
| GPU 空闲显存 ≥ 8 GB | 900 px |

空闲显存在读图时现查；可用环境变量 `NST_MAX_SIZE=800` 覆盖（显存波动大的机器），也可用 `--size` 对单次运行覆盖。缩放只按最长边做、保持比例，比上限小的图保持原尺寸。

## 命令行

```bash
# 单组
python aa.py -c images/Mona_lisa.jpg -s images/d.jpg -o output/result.jpg

# 批量：2 张内容图 x 3 张风格图 = 6 个结果，按 内容__风格.jpg 命名
python aa.py -c images/a.png images/Mona_lisa.jpg -s images/d.jpg images/c.jpg images/b.jpg --out-dir output/batch

# 想省时 / 想更精细，或强制走 CPU
python aa.py -c images/a.png -s images/d.jpg --size 512 --steps 400 --device cpu
```

全部参数：`--content/-c`、`--style/-s`（都用空格分隔多个路径）、`--out/-o`、`--out-dir`、`--steps`（700）、`--size`、`--content-weight`（1.0）、`--style-weight`（1e9）、`--tv-weight`（1e-6）、`--device {auto,cuda,cpu}`。进度每 10% 打印一次。界面照旧只跑单组。

## 效果

| | | |
| --- | --- | --- |
| ![油画](docs/examples/style-oil.jpg) | ![版画](docs/examples/style-woodcut.jpg) | ![国画](docs/examples/style-chinese.jpg) |
| 油画 | 版画 | 国画 |

界面里的内容图与风格样图都在 `images/` 下。

## 环境要求

- Python 3.9+
- PyTorch + torchvision（`pip install torch torchvision`；要 CUDA 版按 pytorch.org 的选择器装）
- Pillow、NumPy；只用命令行时不需要 PyQt5

```bash
pip install -r requirements.txt
```

## 运行

```bash
python App.py    # 界面
python aa.py -c <内容图> -s <风格图> -o <输出.jpg>    # 命令行
```

首次运行会下载 VGG19-BN 权重（约 549 MB）到 `./model`——`aa.py` 里设了 `TORCH_HOME=./model`；权重不进仓库，下载后本地复用。

### 打包

`App.spec` 是 PyInstaller 的打包配置，`pyinstaller App.spec` 可打出 Windows 程序（构建产物已被 git 忽略）。

## 目录结构

```text
App.py              界面：选图、后台线程、进度条、保存
aa.py               算法（VGG19-BN 特征、Gram 矩阵、损失、LBFGS 迭代）+ 命令行入口
App.spec            PyInstaller 打包配置
images/             示例内容图与风格图
UI.png              上面的界面截图
docs/examples/      几张效果图
docs/reports/       课程论文与实验报告（仅本地，不入库）
requirements.txt    依赖
```

## 已知局限

- 界面一次只跑一组图，批量交给命令行
- 基于优化的迁移本身就慢：每张图几百次 LBFGS 迭代（在 4 GB 的笔记本 GPU 上，320 px、40 步的快速自测约 24 秒）
- 提高分辨率是纯粹的「时间换质量」，自适应上限只是对机器承受力的估计，不是实测标定
- 课程项目出身，层对比实验只留在注释里，没有做成可跑的对比脚本

## 许可

MIT，详见 [LICENSE](LICENSE)。
