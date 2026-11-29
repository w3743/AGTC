"""CUDA graph scheduling for one-token MuJoCo policy inference."""
import torch


def capture_policy_steps(model):
    eager = model.forward
    graphs = {}

    def forward(observation, state=None, reset=None, cache=False):
        if (torch.is_grad_enabled() or not observation.is_cuda or observation.shape[1] != 1
                or reset is None or not cache):
            return eager(observation, state, reset, cache)
        key = (observation.shape[0], torch.is_inference_mode_enabled())
        if key not in graphs:
            zeros = model.backbone.axiom.initial(observation.shape[0], observation.device)
            static_x, static_cut = observation.clone(), reset.clone()
            static_state = tuple(x.clone() for x in (zeros if state is None else state))
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                eager(static_x, static_state, static_cut, cache)
            torch.cuda.current_stream().wait_stream(warm)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = eager(static_x, static_state, static_cut, cache)
            graphs[key] = graph, static_x, static_cut, static_state, zeros, outputs
        graph, static_x, static_cut, static_state, zeros, outputs = graphs[key]
        static_x.copy_(observation)
        static_cut.copy_(reset)
        for slot, value in zip(static_state, zeros if state is None else state):
            slot.copy_(value)
        graph.replay()
        return outputs

    model.forward = forward
