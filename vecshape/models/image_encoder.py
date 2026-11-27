import torch
from torch import nn
from torchvision.transforms import functional as vision
from transformers import AutoModel

from ..utils.image import IMAGENET_MEAN, IMAGENET_STD


class DINOv2FeatureExtractor(nn.Module):
    def __init__(self, model_name_or_path, revision, image_size, local_files_only):
        super().__init__()
        self.image_size = image_size
        self.backbone = AutoModel.from_pretrained(
            model_name_or_path, revision=revision, local_files_only=local_files_only,
        )
        self.eval().requires_grad_(False)

    def forward(self, image):
        pixels = vision.resize(image, [self.image_size, self.image_size], antialias=True)
        pixels = vision.normalize(pixels, IMAGENET_MEAN, IMAGENET_STD)
        cond = self.backbone(pixels).last_hidden_state.to(image.dtype)
        uncond = torch.zeros_like(cond)
        return torch.cat((cond, uncond), dim=0)
