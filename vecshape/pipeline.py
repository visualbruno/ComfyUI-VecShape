"""Single-image Stage 1 inference from a Hugging Face model repository."""

from contextlib import contextmanager
from pathlib import Path

from huggingface_hub import constants, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
import torch

from .models import ShapeVAEDecoder, VecSetDiT
from .models.attention import use_attention_backend
from .models.checkpoint import load_model, read_config
from .models.image_encoder import DINOv2FeatureExtractor
from .schedulers import sample_velocity
from .utils.image import BackgroundRemover, prepare_image
from .utils.mesh import Mesh, SurfaceGrid


@contextmanager
def _active(module, device):
    try:
        module.to(device)
        with torch.autocast("cuda", torch.float16, cache_enabled=False):
            yield
    finally:
        module.cpu()
        torch.cuda.empty_cache()


class VecShapePipeline:
    def __init__(self, repo, *, revision, local_files_only, attention_backend="auto"):
        local = Path(repo).expanduser()
        self.repo = local if local.is_dir() else str(repo)
        self.revision = revision
        self.local_files_only = local_files_only or constants.HF_HUB_OFFLINE
        self.attention_backend = attention_backend
        self.device = torch.device("cpu")
        try:
            config = self._read_config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            config = {}
        index = self._read_config(config.get("model_index", "model_index.json"))
        dit_dir, vae_dir = index["dit"], index["vae_decoder"]
        vae = self._read_config(f"{vae_dir}/config.json")
        # Cast linear weights on CPU while loading; keep normalization weights in FP32 for autocast.
        self.dit = load_model(
            VecSetDiT, self._read_config(f"{dit_dir}/config.json"),
            self._model_file(f"{dit_dir}/model.safetensors"), half_linear=True,
        )
        self.decoder = load_model(
            ShapeVAEDecoder, vae["architecture"], self._model_file(f"{vae_dir}/model.safetensors")
        )
        self.grid = SurfaceGrid(**vae["mesh"])
        self.latent_scale = vae["latent_scale"]
        self.latent_shift = vae["latent_shift"]
        self.sampling = index["sampling"]
        self.vision = index["conditioning"]
        self.image_encoder = None
        self._remover = None

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path, *, revision=None,
        local_files_only=False, attention_backend="auto",
    ):
        """Load from a Hugging Face model ID or a directory with per-component safetensors."""
        return cls(
            pretrained_model_name_or_path,
            revision=revision,
            local_files_only=local_files_only,
            attention_backend=attention_backend,
        )

    def _model_file(self, filename):
        if isinstance(self.repo, Path):
            return self.repo / filename
        return Path(hf_hub_download(
            self.repo, filename, revision=self.revision, local_files_only=self.local_files_only
        ))

    def _read_config(self, filename):
        return read_config(self._model_file(filename))

    def to(self, device):
        """Select the GPU used by each inference phase."""
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("Stage 1 inference requires a CUDA-compatible GPU")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        return self

    @torch.inference_mode()
    def remove_background(self, image):
        """Return the full-size RGBA foreground used for image conditioning."""
        if self.device.type == "cpu":
            self.to("cuda")
        if self._remover is None:
            self._remover = BackgroundRemover(self.vision, local_files_only=self.local_files_only)
        with torch.cuda.device(self.device):
            return self._remover(image, self.device)

    @torch.no_grad()
    def __call__(
        self, image, *, num_latents=None, num_inference_steps=None, guidance_scale=None, seed=None,
        target_faces=None,
    ) -> Mesh:
        if num_latents is None:
            num_latents = self.sampling["num_latents"]
        if num_inference_steps is None:
            num_inference_steps = self.sampling["steps"]
        if guidance_scale is None:
            guidance_scale = self.sampling["guidance_scale"]
        if type(num_latents) is not int or num_latents < 1:
            raise ValueError("num_latents must be a positive integer")
        if num_inference_steps < 1:
            raise ValueError("num_inference_steps must be positive")
        if target_faces is not None and (not isinstance(target_faces, int) or target_faces < 10000):
            raise ValueError("target_faces must be an integer of at least 10000")
        if self.device.type == "cpu":
            self.to("cuda")
        if self.image_encoder is None:
            self.image_encoder = DINOv2FeatureExtractor(
                self.vision["model"], self.vision.get("revision"), self.vision["image_size"], self.local_files_only
            )
        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        pixels = prepare_image(image, self.device, self.vision, self.remove_background)
        with _active(self.image_encoder, self.device):
            cond = self.image_encoder(pixels)
        shape = (1, num_latents, self.dit.latent_dim)
        latents = torch.randn(shape, device=self.device, dtype=torch.float32, generator=generator)
        with use_attention_backend(self.attention_backend, self.device):
            with _active(self.dit, self.device):
                latents = sample_velocity(
                    self.dit, latents, cond, steps=num_inference_steps, guidance_scale=guidance_scale,
                    training_timesteps=self.sampling["training_timesteps"],
                )
            with _active(self.decoder, self.device):
                shape_features = self.decoder((1.0 / self.latent_scale) * latents + self.latent_shift)
            with _active(self.decoder.field, self.device):
                volume = self.grid.sample(self.decoder.field, shape_features)
        mesh = self.grid.extract(volume)
        return mesh.clean(target_faces)
