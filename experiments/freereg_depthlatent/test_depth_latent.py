import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from .depth_latent import DirectDepthProcessor, direct_depth_features


class TestDirectDepth(unittest.TestCase):
    def setUp(self):
        self.hint = torch.linspace(0, 1, 48).reshape(1, 3, 4, 4)
        self.posterior = Mock()
        self.posterior.mode.return_value = self.hint.mean(dim=1, keepdim=True)
        self.model = Mock()
        self.model.encode_first_stage.return_value = self.posterior
        self.model.get_first_stage_encoding.side_effect = lambda z: z * 0.5
        self.model.q_sample.side_effect = lambda z, _, noise: z + noise
        self.model.get_learned_conditioning.return_value = torch.zeros(1, 8, 4)
        self.model.control_model.return_value = [torch.ones(1, 1, 4, 4)]
        self.model.model.diffusion_model.return_value = (None, [torch.zeros(1, 2, 4, 4)])
        self.capture = SimpleNamespace(model=self.model, tlist=torch.tensor([150]), a_prompt='quality',
                                       control_scales=[0.25], only_mid_control=False)

    def test_direct_depth_data_and_call_path(self):
        features = direct_depth_features(self.capture, self.hint, 'test')
        enc = self.model.encode_first_stage.call_args.args[0]
        torch.testing.assert_close(enc, self.hint * 2 - 1)
        self.posterior.mode.assert_called_once_with()
        self.posterior.sample.assert_not_called()
        z, t = self.model.q_sample.call_args.args
        torch.testing.assert_close(z, self.posterior.mode.return_value * .5)
        self.assertIs(t, self.capture.tlist)
        self.model.get_learned_conditioning.assert_called_once_with(['test, quality'])
        self.model.control_model.assert_called_once()
        self.model.model.diffusion_model.assert_called_once()
        control = self.model.control_model.call_args.kwargs
        unet = self.model.model.diffusion_model.call_args.kwargs
        self.assertIs(control['hint'], self.hint)
        self.assertIs(control['x'], unet['x'])
        torch.testing.assert_close(unet['control'][0], torch.ones(1, 1, 4, 4) * .25)
        self.assertTrue(unet['per_layers'])
        self.model.apply_model.assert_not_called()
        self.model.decode_first_stage.assert_not_called()
        self.assertEqual(tuple(features[0].shape), (2, 4, 4))
        self.assertFalse(features[0].requires_grad)

    def test_noise_is_repeatable_and_preserves_cpu_rng(self):
        state = torch.random.get_rng_state()
        direct_depth_features(self.capture, self.hint, 'test')
        torch.rand(12)
        direct_depth_features(self.capture, self.hint, 'test')
        noises = [call.kwargs['noise'] for call in self.model.q_sample.call_args_list]
        torch.testing.assert_close(*noises, rtol=0, atol=0)
        actual = torch.random.get_rng_state()
        state_generator = torch.Generator()
        state_generator.set_state(state)
        torch.rand(12, generator=state_generator)
        self.assertTrue(torch.equal(actual, state_generator.get_state()))

    def test_no_generated_image_api(self):
        processor = DirectDepthProcessor(self.capture)
        self.assertFalse(hasattr(processor, 'ddim_sampler'))
        with self.assertRaisesRegex(ValueError, 'does not generate'):
            processor.control_process(self.hint, final_output=True)


if __name__ == '__main__':
    unittest.main()
