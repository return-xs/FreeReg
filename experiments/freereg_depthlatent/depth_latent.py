"""Directly read frozen diffusion features from the observed depth map."""
import torch

from tools.controlnet.diff_feature.control_dpt import dpt_processor


@torch.no_grad()
def direct_depth_features(capturer, hint, prompt, *, noise_seed=3107):
    """Use the original [0,1] depth hint to condition one frozen forward."""
    model = capturer.model
    timestep = capturer.tlist
    posterior = model.encode_first_stage(hint.mul(2).sub(1))
    latent = model.get_first_stage_encoding(posterior.mode())
    rng = torch.Generator(device='cpu').manual_seed(noise_seed)
    noise = torch.randn(latent.shape, generator=rng, device='cpu', dtype=torch.float32).to(latent)
    noised = model.q_sample(latent, timestep, noise=noise)
    context = model.get_learned_conditioning([prompt + ', ' + capturer.a_prompt])
    residuals = model.control_model(x=noised, hint=hint, timesteps=timestep, context=context)
    residuals = [residual * scale for residual, scale in zip(residuals, capturer.control_scales)]
    _, features = model.model.diffusion_model(x=noised, timesteps=timestep, context=context,
                                             control=residuals,
                                             only_mid_control=capturer.only_mid_control, per_layers=True)
    return [layer[0].detach() for layer in features]


class DirectDepthProcessor(dpt_processor):
    """Inherit the exact depth preprocessing and feature-output interface."""

    def __init__(self, capturer):
        # Do not instantiate a reverse sampler in the replacement.
        self.capturer = capturer

    def control_process(self, dpt, prompt='', final_output=False):
        if final_output:
            raise ValueError('The depth-feature-only path does not generate an image')
        return direct_depth_features(self.capturer, dpt, prompt)
