# 图像风格迁移（PyTorch + PyQt5）

> 经典 Gatys 方法的神经风格迁移：VGG19-BN 提特征、LBFGS 直接优化输出图、Gram 矩阵算风格损失，外面套一个 PyQt5 桌面界面，不用命令行也能跑。

中文 | [English](README.md)

![界面截图](UI.png)

## 功能

在窗口里选一张内容图和一张风格图，点运行，程序会优化出一张保留内容构图、吸收风格笔触的新图；过程中显示进度，结果保存为 `output.jpg`。

## 方法

| 环节 | 实现 |
| --- | --- |
| 特征提取 | `torchvision.models.vgg19_bn(weights=DEFAULT)`，只用 `.features`，参数冻结 |
| 风格层 | `{1, 6, 11, 20, 29}`，即 conv1_1 到 conv5_1，各算 Gram 矩阵后与风格图做 MSE |
| 内容层 | `{21, 30}`，即 conv4_2 与 conv5_2，与内容图做 MSE |
| 优化器 | `LBFGS`，优化对象是输出图本身（不是网络权重），700 步 |
| 损失 | `α · 内容 + β · 风格 + tv_weight · TV`，初始 α=1、β=1e9 |
| 动态权重 | 每 100 步 α ×= 0.8、β ×= 1.5，让结果从内容逐步偏向风格 |
| 平滑 | 全变分损失（1e-6，按最长边归一化）+ 保存前做 `GaussianBlur(3, 0.5)` |
| 分辨率 | 长边先缩到 400 px 以内再优化 |

层选择不是随手定的：`aa.py` 里保留了做对比实验时注释掉的几组配置（`A1`–`A3` 单层/双层/三层浅层，`B1`–`B3` 深层），当前启用的是那几组对比里效果最好的一组。

## 效果

| | | |
| --- | --- | --- |
| ![油画](docs/examples/style-oil.jpg) | ![版画](docs/examples/style-woodcut.jpg) | ![国画](docs/examples/style-chinese.jpg) |
| 油画 | 版画 | 国画 |

界面里的内容图与风格样图都在 `images/` 下。

## 环境要求

- Python 3.9+
- PyTorch（`requirements.txt` 钉的是 CUDA 12.4 的轮子；纯 CPU 机器改成 `pip install torch torchvision` 即可）
- PyQt5

```bash
pip install -r requirements.txt
```

## 运行

```bash
python App.py
```

首次运行会下载 VGG19-BN 权重（约 549 MB）到 `./model`——`aa.py` 里设了 `TORCH_HOME=./model`；权重不进仓库，下载后本地缓存，之后启动无需再下。

### 打包

`App.spec` 是 PyInstaller 的打包配置，`pyinstaller App.spec` 可打出 Windows 程序（构建产物已被 git 忽略）。

## 目录结构

```text
App.py              界面：选图、后台线程、进度条、保存
aa.py               算法：VGG19-BN 特征、Gram 矩阵、损失、LBFGS 迭代
App.spec            PyInstaller 打包配置
images/             示例内容图与风格图
UI.png              上面的界面截图
docs/examples/      几张效果图
requirements.txt    依赖版本
```

## 已知局限

- 一次只能跑一种风格、出一张图，没有批量模式或命令行
- 400 px 上限是显存妥协，结果不是原分辨率
- 基于优化的迁移本身就慢：每张图要几百次 LBFGS 迭代
- 课程项目出身，层对比实验只留在注释里，没有做成可跑的对比脚本

## 许可

MIT，详见 [LICENSE](LICENSE)。
