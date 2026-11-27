"""Run the P0 Micro-AGTC protocol from the brain-network research directory."""

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
sys.path.insert(0, str(RESEARCH))

from train_compare import _rollout_noise, _train, make_parser, parse_args, rollout_scene


class RolloutGraph:
    """Capture only forward/backward. Sample each scene and apply each update eagerly."""

    def __init__(self, env, model, batch_size, loss_weights, layout_split, observation_gradient_scale=1.0):
        self.env, self.batch_size, self.layout_split = env, batch_size, layout_split
        probe_scene = torch.Generator(device=env.device).manual_seed(104729)
        probe_noise = torch.Generator(device=env.device).manual_seed(130363)
        self.scene, self.world, self.noise = self.sample(probe_scene, probe_noise, 1.0)
        self.scene = type(self.scene)(*(value.clone() for value in self.scene))
        self.world = type(self.world)(*(value.clone() for value in self.world[:-1]), self.world.time)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=env.device)
        stream.wait_stream(torch.cuda.current_stream(env.device))
        with torch.random.fork_rng(devices=[env.device.index or 0]):
            with torch.cuda.stream(stream):
                loss, _ = rollout_scene(env, model, self.scene, self.world, self.noise,
                                        loss_weights=loss_weights,
                                        observation_gradient_scale=observation_gradient_scale)
                loss.backward()
                model.zero_grad(set_to_none=True)
            torch.cuda.current_stream(env.device).wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                loss, self.stats = rollout_scene(env, model, self.scene, self.world, self.noise,
                                                 loss_weights=loss_weights,
                                                 observation_gradient_scale=observation_gradient_scale)
                loss.backward()

    def sample(self, scene_rng, noise_rng, curriculum):
        scene, world = self.env.reset(self.batch_size, generator=scene_rng,
                                      curriculum=curriculum, layout_split=self.layout_split)
        noise = _rollout_noise(self.env, self.batch_size, self.env.T_train, noise_rng)
        return scene, world, noise

    def __call__(self, scene_rng, noise_rng, curriculum):
        scene, world, noise = self.sample(scene_rng, noise_rng, curriculum)
        for static, dynamic in zip((*self.scene, *self.world[:-1]), (*scene, *world[:-1])):
            static.copy_(dynamic)
        self.noise.copy_(noise)
        self.graph.replay()
        return self.stats


def main():
    parser = make_parser()
    parser.add_argument("--cuda-graph", action="store_true")
    args = parse_args(parser)
    if args.cuda_graph and args.device.type != "cuda":
        parser.error("--cuda-graph requires CUDA")
    if not args.output.is_relative_to(HERE):
        parser.error("P0 outputs must stay inside the study directory")
    torch.set_num_threads(args.threads)
    for name in args.models:
        for seed in args.seeds:
            _train(name, seed, args, args.output / f"{name}_seed{seed}",
                   graph_factory=RolloutGraph if args.cuda_graph else None)


if __name__ == "__main__":
    main()
