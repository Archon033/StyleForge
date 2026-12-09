# Neural Style Transfer (PyTorch + PyQt5)

> Classic Gatys-style neural style transfer: VGG19-BN as feature extractor, LBFGS optimising a single output image, Gram-matrix style loss, and a PyQt5 desktop GUI so it can be used without touching the command line.

English | [中文](README.zh-CN.md)

![GUI screenshot](UI.png)

## What it does

Pick a content image and a style image in the window, press run, and the app optimises a new image that keeps the content layout while taking on the style texture. Progress is reported while it runs, and the result is saved to `output.jpg`.

## Method

| Stage | Implementation |
| --- | --- |
| Feature extractor | `torchvision.models.vgg19_bn(weights=DEFAULT)`, `.features` only, frozen |
| Style layers | `{1, 6, 11, 20, 29}` — conv1_1 … conv5_1, gram matrix of each, MSE against the style image |
| Content layers | `{21, 30}` — conv4_2 and conv5_2, MSE against the content image |
| Optimiser | `LBFGS` on the output image itself (not on weights), 700 steps |
| Loss | `α · content + β · style + tv_weight · TV`, starting from α=1, β=1e9 |
| Dynamic weights | every 100 steps α ×= 0.8 and β ×= 1.5, so the result drifts from content towards style |
| Smoothing | total-variation loss (1e-6, normalised by the longest side) plus a light `GaussianBlur(3, 0.5)` before saving |
| Resolution | images are resized to at most 400 px on the long side before optimisation |

The layer choice is not arbitrary: `aa.py` keeps the commented-out configurations from the experiments (`A1`–`A3` single / dual / triple early layers, `B1`–`B3` late layers), and the active setting is the one that scored best on those comparisons.

## Results

| | | |
| --- | --- | --- |
| ![oil painting](docs/examples/style-oil.jpg) | ![woodcut](docs/examples/style-woodcut.jpg) | ![chinese painting](docs/examples/style-chinese.jpg) |
| oil painting | woodcut | Chinese ink |

The content and style samples used in the GUI ship in `images/`.

## Requirements

- Python 3.9+
- PyTorch (the pinned `requirements.txt` points at a CUDA 12.4 wheel; on CPU-only machines install plain `pip install torch torchvision` instead)
- PyQt5

```bash
pip install -r requirements.txt
```

## Running

```bash
python App.py
```

The first run downloads the VGG19-BN weights (about 549 MB) into `./model`, because `aa.py` sets `TORCH_HOME=./model`; the weights are not committed to this repository. The download is cached, so later runs start instantly.

### Packaging

`App.spec` is a PyInstaller spec used to build a single-folder Windows app (`pyinstaller App.spec`). The build output is ignored by git.

## Project layout

```text
App.py              PyQt5 GUI: file pickers, worker thread, progress bar, saving
aa.py               algorithm: VGG19-BN features, Gram matrix, losses, LBFGS loop
App.spec            PyInstaller packaging spec
images/             sample content and style images
UI.png              screenshot used above
docs/examples/      a few result images
requirements.txt    pinned dependencies
```

## Known limitations

- One style per run, and a single output image; there is no batch mode or CLI
- The 400 px cap (a device-memory compromise) means results are not full resolution
- Optimisation-based transfer is slow by design: hundreds of LBFGS steps per image
- Written as a course project; the layer ablations live in comments rather than in a runnable experiment harness

## License

MIT — see [LICENSE](LICENSE).
