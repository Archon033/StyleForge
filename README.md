# StyleForge

> Turn any photo into a painting: neural style transfer in PyTorch (VGG19-BN features, LBFGS optimisation, Gram-matrix style loss), with a PyQt5 desktop GUI and a batch command line.

English | [中文](README.zh-CN.md)

![GUI screenshot](UI.png)

## What it does

Pick a content image and a style image, and the program optimises a new image that keeps the content layout while taking on the style texture. It runs from the GUI (with a live progress bar) or from the command line, where several content/style images can be combined in one go.

## Method

| Stage | Implementation |
| --- | --- |
| Feature extractor | `vgg19_bn` (pretrained), `.features` only, frozen; falls back to the legacy `pretrained=True` API on old torchvision |
| Style layers | `{1, 6, 11, 20, 29}` — conv1_1 … conv5_1, Gram matrix of each, MSE against the style image |
| Content layers | `{21, 30}` — conv4_2 and conv5_2, MSE against the content image |
| Optimiser | `LBFGS` on the output image itself (not on weights), 700 steps by default |
| Loss | `α · content + β · style + tv_weight · TV`, starting from α=1, β=1e9 |
| Dynamic weights | every 100 steps α ×= 0.8 and β ×= 1.5, so the result drifts from content towards style |
| Smoothing | total-variation loss (1e-6, normalised by the longest side) plus a light `GaussianBlur(3, 0.5)` before saving |
| Resolution | longest side capped by `auto_max_size()` — see below; aspect ratio preserved, small images are never upscaled |

The layer choice is not arbitrary: `aa.py` keeps the commented-out configurations from the experiments (`A1`–`A3` single / dual / triple early layers, `B1`–`B3` late layers), and the active setting is the one that scored best on those comparisons.

## Resolution is picked from the machine

Optimisation-based transfer costs grow with the pixel count, so the default cap adapts to the hardware instead of a hard-coded 400 px:

| Environment | Longest side |
| --- | --- |
| CPU only | 320 px |
| GPU with ≥ 3 GB free VRAM | 640 px |
| GPU with ≥ 5 GB free VRAM | 768 px |
| GPU with ≥ 8 GB free VRAM | 900 px |

Free VRAM is read at load time; set `NST_MAX_SIZE=800` to override (power users, or a machine whose free VRAM fluctuates). `--size` overrides it per run. Images are downscaled by the longest side only — the aspect ratio is kept, and images smaller than the cap keep their original size.

## Command line

```bash
# one pair
python aa.py -c images/Mona_lisa.jpg -s images/d.jpg -o output/result.jpg

# batch: 2 contents x 3 styles = 6 outputs, saved as content__style.jpg
python aa.py -c images/a.png images/Mona_lisa.jpg -s images/d.jpg images/c.jpg images/b.jpg --out-dir output/batch

# cheaper / higher quality, or force CPU
python aa.py -c images/a.png -s images/d.jpg --size 512 --steps 400 --device cpu
```

All flags: `--content/-c`, `--style/-s` (both space separated), `--out/-o`, `--out-dir`, `--steps` (700), `--size`, `--content-weight` (1.0), `--style-weight` (1e9), `--tv-weight` (1e-6), `--device {auto,cuda,cpu}`. Progress is printed every 10 %. The GUI keeps working as before and always runs a single pair.

## Results

| | | |
| --- | --- | --- |
| ![oil painting](docs/examples/style-oil.jpg) | ![woodcut](docs/examples/style-woodcut.jpg) | ![chinese painting](docs/examples/style-chinese.jpg) |
| oil painting | woodcut | Chinese ink |

The content and style samples used in the GUI ship in `images/`.

## Requirements

- Python 3.9+
- PyTorch + torchvision (`pip install torch torchvision`; for a CUDA build follow the selector on pytorch.org)
- Pillow, NumPy; PyQt5 only if you use the GUI

```bash
pip install -r requirements.txt
```

## Running

```bash
python App.py    # GUI
python aa.py -c <content> -s <style> -o <out.jpg>    # CLI
```

The first run downloads the VGG19-BN weights (about 549 MB) into `./model`, because `aa.py` sets `TORCH_HOME=./model`; the weights are not committed to this repository and are reused afterwards.

### Packaging

`App.spec` is a PyInstaller spec used to build a single-folder Windows app (`pyinstaller App.spec`). The build output is ignored by git.

## Project layout

```text
App.py              PyQt5 GUI: file pickers, worker thread, progress bar, saving
aa.py               algorithm (VGG19-BN features, Gram matrix, losses, LBFGS loop) + CLI
App.spec            PyInstaller packaging spec
images/             sample content and style images
UI.png              screenshot used above
docs/examples/      a few result images
docs/reports/       course paper and lab report (local only, git-ignored)
requirements.txt    dependencies
```

## Known limitations

- The GUI runs one image pair per click; batch work is the CLI's job
- Optimisation-based transfer is slow by design: hundreds of LBFGS steps per image (a 40-step smoke run at 320 px took about 24 s on a 4 GB laptop GPU)
- Higher resolution is a straight time-for-quality trade-off; the adaptive cap is a guess at what a machine can afford, not a measurement
- Written as a course project; the layer ablations live in comments rather than in a runnable experiment harness

## License

MIT — see [LICENSE](LICENSE).
