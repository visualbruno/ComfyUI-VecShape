"""Prepare the foreground image used for conditioning."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision import transforms


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class BackgroundRemover:
    """Foreground segmentation used for reference images."""

    def __init__(self, config, local_files_only=False):
        from transformers import AutoModelForImageSegmentation

        self.model = AutoModelForImageSegmentation.from_pretrained(
            "ZhengPeng7/BiRefNet",
            revision=config.get("mask_revision"),
            trust_remote_code=True,
            local_files_only=local_files_only,
        ).eval()
        mask_size = config.get("mask_size", 1024)
        self.transform = transforms.Compose(
            [
                transforms.Resize((mask_size, mask_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __call__(self, image, device):
        if isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        batch = self.transform(rgb).unsqueeze(0).to(device)
        self.model.to(device)
        try:
            with torch.autocast("cuda", dtype=torch.float16):
                alpha = self.model(batch)[-1].sigmoid()[0, 0].cpu()
        finally:
            self.model.cpu()
            torch.cuda.empty_cache()
        mask = transforms.ToPILImage()(alpha).resize(rgb.size)
        rgb.putalpha(mask)
        return rgb


def prepare_image(source, device, config, remove_background):
    if isinstance(source, Image.Image):
        if source.mode in ("RGBA", "LA") or "transparency" in source.info:
            pixels = cv2.cvtColor(np.asarray(source.convert("RGBA")), cv2.COLOR_RGBA2BGRA)
        else:
            pixels = cv2.cvtColor(np.asarray(source.convert("RGB")), cv2.COLOR_RGB2BGR)
    else:
        pixels = cv2.imread(str(Path(source)), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise ValueError(f"Cannot read image: {source}")
    if pixels.ndim != 3 or pixels.shape[-1] not in (3, 4):
        raise ValueError("Expected an RGB or RGBA image")
    if pixels.shape[-1] == 3:
        if pixels.dtype != np.uint8:
            raise ValueError("RGB foreground segmentation requires an 8-bit image")
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        # The original RGB input path kept the segmenter's RGB channel order here.
        pixels = np.asarray(remove_background(Image.fromarray(rgb)))

    alpha = pixels[..., 3]
    rows, cols = np.nonzero(alpha.astype(np.uint8, copy=False))
    if rows.size >= 0.001 * alpha.size:
        pixels = pixels[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    coverage = pixels[..., 3:] / 255.0
    composite = (255 * (1 - coverage) + pixels[..., :3] * coverage).astype(pixels.dtype)
    rgb = Image.fromarray(cv2.cvtColor(composite.astype(np.uint8, copy=False), cv2.COLOR_BGR2RGB))
    side = max(rgb.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
    canvas_size = config.get("canvas_size", 1024)
    image = canvas.resize((canvas_size, canvas_size), Image.Resampling.BILINEAR)
    return transforms.ToTensor()(image).unsqueeze(0).to(device)
