"""ComfyUI nodes for VecShape single-image 3D mesh generation."""

import dataclasses
import logging
import os

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import comfy.model_management as mm
import comfy.utils
import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import pack_variable_mesh_batch

from .vecshape import VecShapePipeline
from .vecshape.models.attention import ATTENTION_BACKENDS, resolve_backend, use_attention_backend
from .vecshape.models.image_encoder import DINOv2FeatureExtractor
from .vecshape.pipeline import _active
from .vecshape.schedulers import sample_velocity
from .vecshape.utils.image import BackgroundRemover, prepare_image

log = logging.getLogger("ComfyUI-VecShape")

HF_REPO = "wushuang98/VecShape"
MODEL_FOLDER = "vecshape"
# The DiT runs in FP16 (~7.5 GB) and needs headroom for activations and grid evaluation.
VRAM_REQUIRED = 10 * 1024**3

folder_paths.add_model_folder_path(MODEL_FOLDER, os.path.join(folder_paths.models_dir, MODEL_FOLDER))

VecShapeModel = IO.Custom("VECSHAPE_MODEL")


HF_REPOS = [HF_REPO]
# Files that must exist for a local copy to count as complete.
REQUIRED_FILES = ("model_index.json", "dit/config.json", "dit/model.safetensors",
                  "vae_decoder/config.json", "vae_decoder/model.safetensors")


def _is_complete(path):
    return all(os.path.isfile(os.path.join(path, name)) for name in REQUIRED_FILES)


def _ensure_model(repo_id):
    """Return the models/vecshape folder holding ``repo_id``, downloading it there if missing.

    The repository content sits directly in models/vecshape (model_index.json, dit/, vae_decoder/).
    Every configured vecshape model path is checked (including extra_model_paths.yaml);
    downloads go to the first one.
    """
    paths = folder_paths.get_folder_paths(MODEL_FOLDER)
    for path in paths:
        if _is_complete(path):
            return path
    from huggingface_hub import snapshot_download

    target = paths[0]
    log.info("VecShape model not found locally; downloading %s to %s (~17 GB)", repo_id, target)
    snapshot_download(repo_id, local_dir=target)
    if not _is_complete(target):
        raise FileNotFoundError(f"Download of {repo_id} to {target} is incomplete")
    return target


def _from_cache_or_hub(build, name):
    """Build a Hugging Face model from the local cache, contacting the Hub only if it is missing.

    ``build(local_files_only)`` constructs the model. Loading cache-first avoids transformers'
    per-load HEAD requests that check the Hub for newer revisions.
    """
    try:
        return build(True)
    except OSError:
        log.info("%s not found in the Hugging Face cache; downloading it", name)
        return build(False)


def _ensure_image_encoder(pipe):
    if pipe.image_encoder is None:
        vision = pipe.vision
        pipe.image_encoder = _from_cache_or_hub(
            lambda offline: DINOv2FeatureExtractor(
                vision["model"], vision.get("revision"), vision["image_size"], offline or pipe.local_files_only
            ),
            vision["model"],
        )
    return pipe.image_encoder


def _remove_background(pipe, image):
    """Run VecShape's BiRefNet segmentation, loading the segmenter cache-first."""
    if pipe._remover is None:
        pipe._remover = _from_cache_or_hub(
            lambda offline: BackgroundRemover(pipe.vision, local_files_only=offline or pipe.local_files_only),
            "ZhengPeng7/BiRefNet",
        )
    return pipe.remove_background(image)


def _to_pil(image, mask):
    """Convert one ComfyUI IMAGE item (H, W, C) and optional MASK (H, W) to PIL.

    A mask (foreground = 1) or a 4th image channel becomes the alpha channel, which
    VecShape uses directly. Without either, the image is returned as RGB and VecShape
    segments it with BiRefNet.
    """
    pixels = (image.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    if mask is None:
        if pixels.shape[-1] == 4:
            return Image.fromarray(pixels, "RGBA")
        return Image.fromarray(pixels[..., :3], "RGB")
    height, width = pixels.shape[:2]
    if mask.shape[-2:] != (height, width):
        mask = F.interpolate(mask[None, None].float(), size=(height, width), mode="bilinear")[0, 0]
    alpha = (mask.clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(np.dstack((pixels[..., :3], alpha)), "RGBA")


def _orient_outward(vertices, faces):
    """Flip triangle winding when the signed volume is negative (normals pointing inward)."""
    tri = vertices[faces].astype(np.float64)
    volume = np.einsum("ij,ij->", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    if volume < 0:
        faces = np.ascontiguousarray(faces[:, ::-1])
    return faces


def _comfy_preferred_attention():
    if getattr(mm, "comfy_kitchen_attention_enabled", lambda: False)():
        return "comfy_kitchen"
    if getattr(mm, "flash_attention_enabled", lambda: False)():
        return "flash_attn"
    return None


class VecShapeModelLoader(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VecShapeModelLoader",
            display_name="Load VecShape Model",
            category="VecShape",
            description=(
                "Loads the VecShape DiT and shape decoder from models/vecshape/. "
                "If the model is not there, it is downloaded from Hugging Face into that folder first. "
                "Weights stay in system RAM and are moved to the GPU only while generating."
            ),
            inputs=[
                IO.Combo.Input("model", options=HF_REPOS,
                               tooltip=f"Hugging Face repository; its files are stored in models/{MODEL_FOLDER}/."),
                IO.Combo.Input(
                    "attention_backend",
                    options=list(ATTENTION_BACKENDS),
                    default="auto",
                    tooltip=(
                        "Attention implementation for the DiT and shape decoder. "
                        "'auto' prefers Comfy Kitchen INT8 attention, then FlashAttention 2, then PyTorch SDPA "
                        "(respecting ComfyUI --use-ck-attention / --use-flash-attention flags)."
                    ),
                ),
            ],
            outputs=[VecShapeModel.Output(display_name="vecshape_model")],
        )

    @classmethod
    def execute(cls, model, attention_backend="auto") -> IO.NodeOutput:
        device = mm.get_torch_device()
        resolved = resolve_backend(attention_backend, device=device, preferred=_comfy_preferred_attention())
        source = _ensure_model(model)
        log.info("Loading VecShape from %s (attention: %s)", source, resolved)
        pipeline = VecShapePipeline.from_pretrained(source, attention_backend=resolved)
        pipeline.to(device)
        return IO.NodeOutput(pipeline)


class VecShapeRemoveBackground(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VecShapeRemoveBackground",
            display_name="VecShape Remove Background",
            category="VecShape",
            description=(
                "Segments the foreground with the same BiRefNet model VecShape uses internally. "
                "Use it to inspect or edit the mask before generation; feed both outputs into VecShape Image to Mesh."
            ),
            inputs=[
                VecShapeModel.Input("vecshape_model"),
                IO.Image.Input("image"),
            ],
            outputs=[
                IO.Image.Output(display_name="image"),
                IO.Mask.Output(display_name="mask"),
            ],
        )

    @classmethod
    def execute(cls, vecshape_model, image) -> IO.NodeOutput:
        mm.free_memory(2 * 1024**3, mm.get_torch_device())
        masks = []
        for item in image:
            rgba = _remove_background(vecshape_model, _to_pil(item, None).convert("RGB"))
            masks.append(torch.from_numpy(np.asarray(rgba)[..., 3].astype(np.float32) / 255.0))
        return IO.NodeOutput(image[..., :3], torch.stack(masks))


class VecShapeImageToMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="VecShapeImageToMesh",
            display_name="VecShape Image to Mesh",
            category="VecShape",
            description="Generates an untextured 3D mesh from a single image with VecShape.",
            inputs=[
                VecShapeModel.Input("vecshape_model"),
                IO.Image.Input("image", tooltip="Each image in the batch produces one mesh."),
                IO.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Batch item i uses seed + i."),
                IO.Int.Input("steps", default=50, min=1, max=200,
                             tooltip="Euler sampling steps. 25 is noticeably faster with modest quality loss."),
                IO.Float.Input("guidance_scale", default=5.0, min=0.0, max=20.0, step=0.1, round=0.01,
                               tooltip="Classifier-free guidance. 0 disables CFG (single pass per step)."),
                IO.Int.Input("num_latents", default=4096, min=256, max=32768, step=256,
                             tooltip="Number of shape latent tokens. The model was configured for 4096."),
                IO.Combo.Input("resolution", options=["256", "512", "1024"], default="512",
                               tooltip="Surface extraction grid. 1024 gives finer detail but needs several GB "
                                       "of RAM for marching cubes and produces very dense meshes."),
                IO.Int.Input("target_faces", default=0, min=0, max=10_000_000, step=1000,
                             tooltip="Simplify to this many faces (minimum 10000). 0 keeps the full mesh."),
                IO.Boolean.Input("fix_normals", default=True,
                                 tooltip="Flip triangle winding if the mesh comes out inside-out "
                                         "(negative signed volume), so normals face outward."),
                IO.Mask.Input("mask", optional=True,
                              tooltip="Foreground mask (white = object). Without one, VecShape runs BiRefNet. "
                                      "Note: Load Image's MASK is inverted alpha; pass it through Invert Mask."),
            ],
            outputs=[
                IO.Mesh.Output(display_name="mesh"),
                IO.Image.Output(display_name="conditioning_image",
                                tooltip="The cropped, centered image the model was conditioned on."),
            ],
        )

    @classmethod
    def execute(cls, vecshape_model, image, seed, steps, guidance_scale, num_latents, resolution,
                target_faces, fix_normals, mask=None) -> IO.NodeOutput:
        if 0 < target_faces < 10000:
            raise ValueError("target_faces must be 0 (disabled) or at least 10000")
        pipe = vecshape_model
        device = mm.get_torch_device()
        pipe.to(device)
        grid = dataclasses.replace(pipe.grid, resolution=int(resolution))

        mm.free_memory(VRAM_REQUIRED, device)
        mm.soft_empty_cache()

        batch = image.shape[0]
        # Steps per item: one per sampling step, plus encode, decode and surface extraction.
        pbar = comfy.utils.ProgressBar(batch * (steps + 3))

        def on_step(_):
            mm.throw_exception_if_processing_interrupted()
            pbar.update(1)

        vertices, faces, previews = [], [], []
        for index in range(batch):
            item_mask = None if mask is None else mask[index % mask.shape[0]] if mask.dim() == 3 else mask
            source = _to_pil(image[index], item_mask)

            with torch.cuda.device(device):
                _ensure_image_encoder(pipe)
                pixels = prepare_image(source, device, pipe.vision, lambda rgb: _remove_background(pipe, rgb))
                previews.append(pixels[0].permute(1, 2, 0).float().cpu())
                with _active(pipe.image_encoder, device):
                    cond = pipe.image_encoder(pixels)
                pbar.update(1)

                generator = torch.Generator(device=device).manual_seed((seed + index) % 2**64)
                latents = torch.randn((1, num_latents, pipe.dit.latent_dim), device=device,
                                      dtype=torch.float32, generator=generator)
                with use_attention_backend(pipe.attention_backend, device, preferred=_comfy_preferred_attention()):
                    with _active(pipe.dit, device):
                        latents = sample_velocity(
                            pipe.dit, latents, cond, steps=steps, guidance_scale=guidance_scale,
                            training_timesteps=pipe.sampling["training_timesteps"], callback=on_step,
                        )
                    del cond

                    mm.throw_exception_if_processing_interrupted()
                    with _active(pipe.decoder, device):
                        shape_features = pipe.decoder((1.0 / pipe.latent_scale) * latents + pipe.latent_shift)
                    pbar.update(1)
                    with _active(pipe.decoder.field, device):
                        volume = grid.sample(pipe.decoder.field, shape_features)
                    del shape_features, latents

            mesh = grid.extract(volume)
            del volume
            mm.soft_empty_cache()
            mesh = mesh.clean(target_faces or None)
            mesh_faces = mesh.faces.astype(np.int64)
            if fix_normals:
                mesh_faces = _orient_outward(mesh.vertices, mesh_faces)
            log.info("VecShape mesh %d/%d: %d vertices, %d faces", index + 1, batch,
                     len(mesh.vertices), len(mesh_faces))
            vertices.append(torch.from_numpy(mesh.vertices.astype(np.float32)))
            faces.append(torch.from_numpy(mesh_faces))
            pbar.update(1)

        if batch == 1:
            out_mesh = Types.MESH(vertices[0][None], faces[0][None])
        else:
            out_mesh = pack_variable_mesh_batch(vertices, faces)
        return IO.NodeOutput(out_mesh, torch.stack(previews))


NODES = [VecShapeModelLoader, VecShapeRemoveBackground, VecShapeImageToMesh]
