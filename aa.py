import argparse
import os
import sys
import time
from pathlib import Path

from torch import torch
from torch import optim
from torch import nn
from torchvision.transforms import transforms
from torchvision.models import vgg19_bn
from PIL import Image
# 指定模型缓存目录
os.environ["TORCH_HOME"] = "./model"


def get_device(preference="auto"):
    """按可用性选设备；preference 可为 auto / cuda / cpu。"""
    if preference == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if preference == "cuda":
        print("[warn] CUDA 不可用，回退到 CPU", file=sys.stderr)
    return torch.device("cpu")


def auto_max_size():
    """按实际机器的显存/算力决定长边分辨率（可用环境变量 NST_MAX_SIZE 覆盖）。

    基于优化式迁移的开销约与像素数成正比，长边越大越慢，所以在
    CPU 上保守、在显存充足的卡上才放开。
    """
    override = os.environ.get("NST_MAX_SIZE")
    if override:
        try:
            return max(64, int(override))
        except ValueError:
            print(f"[warn] 忽略无效的 NST_MAX_SIZE={override!r}", file=sys.stderr)

    if not torch.cuda.is_available():
        return 320

    try:
        free_bytes, _ = torch.cuda.mem_get_info()
        free_gb = free_bytes / 1024 ** 3
    except Exception:  # 老版本 CUDA / 驱动异常
        free_gb = 0.0

    if free_gb >= 8:
        return 900
    if free_gb >= 5:
        return 768
    if free_gb >= 3:
        return 640
    return 480


# TV Loss类
class TVLoss(nn.Module):
    def __init__(self, strength=1e-4):
        super().__init__()
        self.strength = strength

    def forward(self, input):
        h_diff = input[:, :, 1:, :] - input[:, :, :-1, :]
        v_diff = input[:, :, :, 1:] - input[:, :, :, :-1]

        # 改进后的归一化方式：按实际差异像素数归一化
        normalization_factor = max(input.shape[2], input.shape[3])  # 使用图像的最大边长
        loss = (
            self.strength
            * (torch.sum(torch.abs(h_diff)) + torch.sum(torch.abs(v_diff)))
            / normalization_factor
        )  # 关键修改点

        return loss


# 加载图像
def load_image(image_path, max_size=None):
    """读图并转张量。

    max_size 为长边上限；None 时按 auto_max_size() 取机器自适应值。
    只在超尺寸时等比缩小，小图不放大，也不再压成正方形。
    """
    if max_size is None:
        max_size = auto_max_size()

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    longest = max(width, height)
    if longest > max_size:
        scale = max_size / longest
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = image.resize(new_size, Image.LANCZOS)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.Normalize(mean=[0.45, 0.4, 0.4], std=[0.2, 0.2, 0.2]),
        ]
    )

    image = transform(image).unsqueeze(0)  # 添加批次维度
    return image


# 保存图像
def save_image(tensor, path):
    image = tensor.clone().detach()
    image = image.squeeze(0)  # 去掉批次维度

    image = transforms.ToPILImage()(image)
    image.save(path)


# 定义VGG19模型，只提取特定层的特征
class VGG(nn.Module):
    def __init__(self):
        super(VGG, self).__init__()
        try:  # torchvision >= 0.13
            vgg = vgg19_bn(weights="DEFAULT")
        except TypeError:  # 老版本 torchvision 只有 pretrained 参数
            vgg = vgg19_bn(pretrained=True)
        self.features = vgg.features.eval()

        # 风格层
        self.style_layers = {
            1,
            6,
            11,
            20,
            29,
        }  # conv1_1, conv2_1, conv3_1, conv4_1, conv5_1
        # 内容层
        self.content_layers = {21, 30}  # conv4_2 + conv5_2

        # # 实验 A1 - 单个靠前层
        # self.content_layers = {6}  # conv2_1
        # # 风格层 - 偏重浅层特征
        # self.style_layers = {1, 6, 11}  # conv1_1, conv2_1, conv3_1

        # 实验 A2 - 两个靠前层
        # # 内容层 - 两个靠前层
        # self.content_layers = {6, 11}  # conv2_1 + conv3_1
        # # 风格层 - 均衡分布
        # self.style_layers = {1, 6, 11, 15}  # conv1_1, conv2_1, conv3_1, conv3_2

        # 实验 A3 - 三个靠前层
        # 内容层 - 三个靠前层
        # self.content_layers = {1, 6, 11}  # conv1_1 + conv2_1 + conv3_1
        # # 风格层 - 全范围分布
        # self.style_layers = {1, 6, 11, 20, 29}  # conv1_1到conv5_1

        # # # 实验 B1 - 单个靠后层
        # 内容层 - 单个靠后层
        # self.content_layers = {29}  # conv5_1
        # # 风格层 - 偏重深层特征
        # self.style_layers = {15, 20, 29}  # conv3_2, conv4_1, conv5_1

        # # # 实验 B2 - 两个靠后层
        # # 内容层 - 两个靠后层
        # self.content_layers = {20, 29}  # conv4_1 + conv5_1
        # # 风格层 - 均衡分布
        # self.style_layers = {11, 15, 20, 29}  # conv3_1到conv5_1

        # # # # 实验 B3 - 三个靠后层
        # # # 内容层 - 三个靠后层
        # self.content_layers = {15, 20, 29}  # conv3_2 + conv4_1 + conv5_1
        # # 风格层 - 全范围分布
        # self.style_layers = {1, 6, 11, 20, 29}  # conv1_1到conv5_1

    def forward(self, x):
        features = []
        for i, layer in enumerate(self.features):
            x = layer(x)
            if i in self.style_layers or i in self.content_layers:
                features.append(x)
        return features


# 内容损失函数
class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()

    def forward(self, input):
        return nn.functional.mse_loss(input, self.target)


# 风格损失函数
class StyleLoss(nn.Module):
    def __init__(self, target):
        super(StyleLoss, self).__init__()
        self.target = self.gram_matrix(target).detach()

    def gram_matrix(self, input):
        batch_size, channels, height, width = input.size()
        features = input.view(batch_size * channels, height * width)
        G = torch.mm(features, features.t())
        return G.div(batch_size * channels * height * width)

    def forward(self, input):
        G = self.gram_matrix(input)
        return nn.functional.mse_loss(G, self.target)


def post_process(tensor):
    # 添加轻微的高斯模糊以减少噪点
    blur = transforms.GaussianBlur(kernel_size=3, sigma=0.5)
    return blur(tensor)


# 图像风格迁移
def style_transfer(
    content_img,
    style_img,
    num_steps=700,  # 700轮次
    style_weight=1e9,
    content_weight=1,
    tv_weight=1e-6,  # 设tv_weight为1e-6
    progress_callback=None,  # 新增TV Loss权重参数
    device=None,  # auto / cuda / cpu，None 等同 auto
):
    device = get_device(device or "auto")

    # 初始化TV Loss模块
    tv_loss = TVLoss(strength=tv_weight).to(device)

    # 动态权重参数（使用列表实现闭包内修改）
    alpha = [content_weight]
    beta = [style_weight]

    content_img = content_img.to(device)
    style_img = style_img.to(device)

    model = VGG().to(device)

    # 提取风格和内容特征
    style_features = model(style_img)
    content_features = model(content_img)

    # 初始化输入图像（使用内容图像作为初始图像）
    input_img = content_img.clone().requires_grad_(True).to(device)

    # 定义优化器
    optimizer = optim.LBFGS([input_img])

    style_losses = []
    content_losses = []

    # 创建损失模块
    for sf, cf in zip(style_features, content_features):
        content_losses.append(ContentLoss(cf))
        style_losses.append(StyleLoss(sf))

    run = [0]
    while run[0] <= num_steps:

        def closure():
            optimizer.zero_grad()

            # 动态调整权重（每100次迭代）
            if run[0] % 100 == 0 and run[0] != 0:
                alpha[0] *= 0.8  # 内容权重缓慢减小
                beta[0] *= 1.5  # 风格权重缓慢增加
                print(f"\n调整权重：α={alpha[0]:.1e}, β={beta[0]:.1e}")

            input_features = model(input_img)
            content_loss = 0
            style_loss = 0

            # 计算内容损失
            content_loss = sum(
                alpha[0] * cl(input_f)
                for cl, input_f in zip(content_losses, input_features)
            )

            # 计算风格损失
            style_loss = sum(
                beta[0] * sl(input_f)
                for sl, input_f in zip(style_losses, input_features)
            )

            # 新增TV Loss计算
            tv_loss_value = tv_loss(input_img)

            # 组合总损失
            loss = content_loss + style_loss + tv_loss_value
            loss.backward()

            run[0] += 1

            if progress_callback is not None:
                progress = int((run[0] / num_steps) * 100)
                progress_callback(min(100, progress))  # 确保不超过100%
            if run[0] % 50 == 0:
                print(
                    f"Step {run[0]}, "
                    f"Content loss: {content_loss.item():.2f}, "
                    f"Style loss: {style_loss.item():.2f}, "
                    f"TV loss: {tv_loss_value.item():.4f}"  # 新增TV Loss显示
                )

            return loss

        optimizer.step(closure)

    # 取消归一化并返回结果
    # unnormalize = transforms.Normalize(
    #     mean=[-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225],
    #     std=[1 / 0.229, 1 / 0.224, 1 / 0.225],
    # )
    unnormalize = transforms.Normalize(
        mean=[-0.45 / 0.2, -0.4 / 0.2, -0.4 / 0.2], std=[1 / 0.2, 1 / 0.2, 1 / 0.2]
    )
    result = unnormalize(input_img)
    result = post_process(result)
    return result


def _build_parser():
    parser = argparse.ArgumentParser(
        description="图像风格迁移：内容图 x 风格图 -> 迁移结果（多图自动两两组合）"
    )
    parser.add_argument("-c", "--content", nargs="+", required=True, help="内容图路径，可给多个")
    parser.add_argument("-s", "--style", nargs="+", required=True, help="风格图路径，可给多个")
    parser.add_argument("-o", "--out", help="输出文件路径（只跑一组时使用）")
    parser.add_argument("--out-dir", default="output", help="批量输出目录，默认 output/")
    parser.add_argument("--steps", type=int, default=700, help="LBFGS 迭代步数，默认 700")
    parser.add_argument("--size", type=int, default=None, help="长边上限，默认按机器自适应")
    parser.add_argument("--content-weight", type=float, default=1.0)
    parser.add_argument("--style-weight", type=float, default=1e9)
    parser.add_argument("--tv-weight", type=float, default=1e-6)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    size = args.size or auto_max_size()
    device = get_device(args.device)
    jobs = [(c, s) for c in args.content for s in args.style]
    print(f"设备={device.type}  长边上限={size}px  步数={args.steps}  任务数={len(jobs)}")

    for index, (content_path, style_path) in enumerate(jobs, 1):
        print(f"\n[{index}/{len(jobs)}] {Path(content_path).name} + {Path(style_path).name}")
        content_img = load_image(content_path, size)
        style_img = load_image(style_path, size)

        last_shown = [-10]

        def show_progress(percent):
            if percent // 10 != last_shown[0] // 10:
                last_shown[0] = percent
                print(f"  {percent:3d}%", flush=True)

        start = time.time()
        result = style_transfer(
            content_img,
            style_img,
            num_steps=args.steps,
            style_weight=args.style_weight,
            content_weight=args.content_weight,
            tv_weight=args.tv_weight,
            progress_callback=show_progress,
            device=args.device,
        )

        if args.out and len(jobs) == 1:
            output_path = Path(args.out)
        else:
            output_path = Path(args.out_dir) / f"{Path(content_path).stem}__{Path(style_path).stem}.jpg"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_image(result, str(output_path))
        print(f"  -> {output_path}  ({time.time() - start:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
