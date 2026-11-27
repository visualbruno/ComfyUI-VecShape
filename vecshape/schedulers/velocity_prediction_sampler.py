import numpy as np
import torch
from tqdm import tqdm


def sample_velocity(model, latents, cond, *, steps, guidance_scale, training_timesteps, callback=None):
    """Euler sampling with image-conditioned tokens first in the CFG batch.

    ``callback(step)`` runs after every step (ComfyUI uses it for progress and interrupts).
    """
    sigmas = torch.from_numpy(np.linspace(0, 1, steps)).to(device=latents.device, dtype=torch.float32)
    timesteps = sigmas * training_timesteps
    delta_sigmas = torch.cat((sigmas[1:], sigmas.new_ones(1))) - sigmas
    use_cfg = guidance_scale > 0
    if not use_cfg:
        cond = cond[:1]
    for step, (t, dt) in enumerate(tqdm(zip(timesteps, delta_sigmas), total=steps, desc="Sampling VecShape")):
        model_input = torch.cat((latents, latents)) if use_cfg else latents
        timestep = t.expand(len(model_input)).to(latents.dtype) / training_timesteps
        velocity = model(model_input, timestep, cond)
        if use_cfg:
            v_cond, v_uncond = velocity.chunk(2)
            velocity = v_uncond + guidance_scale * (v_cond - v_uncond)
        latents = (latents.float() + dt * velocity).to(velocity.dtype)
        if callback is not None:
            callback(step)
    return latents
