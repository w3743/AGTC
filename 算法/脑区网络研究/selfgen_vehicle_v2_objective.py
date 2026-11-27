"""Training-only navigation labels and CUDA-captured imitation objective."""

import torch
from torch.nn import functional as F
from torch.utils._pytree import tree_map

import selfgen_vehicle_env as env
import selfgen_vehicle_study as v1


def navigation_labels(state, scene, t):
    goal = env.selected_target(scene, t)
    side = (goal[:, 1] > scene.row_y).float()
    command_known = (t >= 12) & torch.ones_like(scene.has_fault)
    need_dock = scene.low_battery & ~state.charged
    local_y = (state.y - scene.row_y).clamp(-1.5, 1.5)
    in_row = (state.x >= 4.0) & (state.x <= 10.4)
    tracks = torch.stack((state.left, state.right), -1) / env.MAX_SPEED
    delta = scene.charger - torch.stack((state.x, state.y), -1)
    gap = scene.half_row_width - env.HALF_WIDTH_M * state.heading.cos().abs()
    gap -= env.HALF_LENGTH_M * state.heading.sin().abs() + local_y.abs()
    return torch.stack((
        side, command_known.float(), need_dock.float(), state.success.float(),
        state.x.clamp(-2, 16) / 12, local_y, in_row.float(),
        delta[:, 0].clamp(-2, 2) / 2, delta[:, 1].clamp(-1, 1), gap.clamp(-0.4, 0.2) * 3,
        tracks[:, 0], tracks[:, 1], env.ground_grip(state, scene), env.effective_left_drag(scene, t),
    ), -1)


def objective(out, obs, action, weights, labels, navigation, dynamics):
    loss, imitation, world = v1.controls_loss(out, obs, action, weights)
    if labels is None:
        return loss, imitation, world, loss.new_zeros(())
    x = out["embedding"]
    unweighted = torch.ones_like(weights)
    in_row = labels[..., 6]

    def average(value, mask):
        return (value * mask).sum() / mask.sum().clamp_min(1)

    def classify(index, target, mask):
        return average(F.binary_cross_entropy_with_logits(x[..., index], target, reduction="none"), mask)

    def regress(index, target, mask):
        return average(F.smooth_l1_loss(x[..., index], target, beta=0.10, reduction="none"), mask)

    nav = (
        1.0 * classify(0, labels[..., 0], labels[..., 1])
        + 0.25 * classify(1, labels[..., 2], unweighted)
        + 0.20 * classify(2, labels[..., 3], unweighted)
        + 0.50 * regress(3, labels[..., 4], unweighted)
        + 0.75 * regress(4, labels[..., 5], 1 + 2 * in_row)
        + 0.20 * regress(5, labels[..., 7], labels[..., 2])
        + 0.35 * regress(6, labels[..., 8], labels[..., 2])
        + 0.45 * regress(7, labels[..., 9], in_row)
        + 0.25 * regress(8, labels[..., 13], unweighted)
    )
    track = labels[..., 10:12] * env.MAX_SPEED
    travel = env.MAX_ACCEL * env.DT
    gain = torch.stack((labels[..., 12] * labels[..., 13], labels[..., 12]), -1)

    def ground(u):
        return gain * (track + ((u * env.MAX_SPEED - track) * 0.52).clamp(-travel, travel))

    speed_error = ground(out["action"]) - ground(action)
    yaw_error = (speed_error[..., 1] - speed_error[..., 0]) / env.TRACK_GAUGE_M
    velocity_error = speed_error.mean(-1)
    next_pose = average(
        (0.60 + 1.90 * in_row) * F.smooth_l1_loss(yaw_error, torch.zeros_like(yaw_error), beta=0.10, reduction="none")
        + 0.60 * F.smooth_l1_loss(velocity_error, torch.zeros_like(velocity_error), beta=0.08, reduction="none"),
        weights,
    )
    return loss + navigation * nav + dynamics * next_pose, imitation, world, nav.detach()


class NavigationChunk:
    def __init__(self, model, inputs, state, use_graph, navigation, dynamics):
        self.model = model
        self.navigation, self.dynamics = navigation, dynamics
        self.graph = None
        self.graph_error = None
        if use_graph:
            self.inputs = tuple(value.clone() for value in inputs)
            self.state = tree_map(torch.clone, state)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.eager(self.inputs, self.state)
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.result = self.eager(self.inputs, self.state)

    def eager(self, inputs, state):
        obs, actions, weights, labels = inputs
        self.model.zero_grad(set_to_none=True)
        out, state = self.model(obs[:, :-1], state)
        loss, imitation, world, nav = objective(out, obs, actions, weights, labels, self.navigation, self.dynamics)
        loss.backward()
        return v1.detached(state), imitation, world, nav

    def __call__(self, inputs, state):
        if self.graph is None:
            return self.eager(inputs, state)
        with torch.no_grad():
            for static, incoming in zip(self.inputs, inputs, strict=True):
                static.copy_(incoming)
            v1.static_copy(self.state, state)
        self.graph.replay()
        return self.result
