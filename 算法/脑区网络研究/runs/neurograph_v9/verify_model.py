"""在 CPU 上复现关键期、断点恢复、反馈退役和纯无环调度。"""
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import torch

from .model import NeuroGraphV9, SiliconCostV9
from neurograph_v2.plasticity import PlasticityConfig


def verify():
    config = replace(PlasticityConfig(), period=10, warmup=10, sprout_count=0,
                     probation_ticks=100, consolidated_ticks=300, maximum_stability=300,
                     spacing_ticks=10, grace_intervals=0)

    def make(strength):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(9)
            graph = NeuroGraphV9(16, 24)
        graph.set_edge(2, 0, 1., 1.)
        with torch.no_grad():
            graph.apical_scale.fill_(strength)
        return graph, SiliconCostV9(graph, config, total_steps=1000)

    def observe(controller, indices):
        for index in indices:
            controller.index = index
            controller.branch_sample = {(d, "gru"): 1. for d in controller.columns}
            controller.advance(([[1.] * 5 for _ in range(5)], [1.] * 4,
                                [[1.] * 5 for _ in range(5)], [1.] * 4), 1000)

    graph, controller = make(.030005)
    assert abs(float(graph.apical_scale[1].detach())) > .03
    assert abs(float(graph.apical_scale[1].detach().tanh())) < .03
    observe(controller, range(10, 350, 10))
    assert controller.branches[0, "delta"][0].age == 34
    assert controller.edges[3, 1].utility_ema > 0.
    assert not any(e["kind"].endswith("_fade") for e in controller.events)

    graph.lifecycle = controller.record()
    checkpoint = deepcopy(graph.state_dict())
    restored = NeuroGraphV9(16, 24)
    restored.load_state_dict(checkpoint)
    resumed = SiliconCostV9(restored, config, total_steps=1000)
    assert resumed.index == 340 and resumed.critical_step == 350
    assert resumed.branches[0, "delta"][0].age == 34
    observe(resumed, range(350, 550, 10))
    events = resumed.events
    assert min(e["update"] for e in events if e["kind"] == "branch_fade") == 350
    assert {(e["src"], e["dst"]) for e in events if e["kind"] == "edge_apoptosis"} == {(3, 1), (2, 0)}
    assert all(e["update"] >= 350 for e in events if e["kind"].endswith("_fade"))
    topology = restored.export_topology()
    assert not any(group["cyclic"] for group in topology["components"])
    assert topology["active_branches"] == {"gru": 4, "delta": 0}
    assert all(col.delta_gate.item() == 0. for col in restored.columns)

    features = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(9))
    with torch.no_grad(), patch.object(restored, "_cyclic", side_effect=AssertionError("无环图进入逐拍环路径")):
        full, _ = restored(features)
        state = None
        frames = []
        for x in features.unbind(1):
            output, state = restored(x[:, None], state)
            frames.append(output)
        streamed = torch.cat(frames, dim=1)
    torch.testing.assert_close(full, streamed, atol=1e-5, rtol=1e-5)

    graph, controller = make(.15)
    observe(controller, range(10, 550, 10))
    assert graph.edges[1][3] and graph.edges[0][2]
    assert any(group["cyclic"] for group in graph.export_topology()["components"])
    return dict(passes=True, restored_at_update=340, first_branch_fade=350,
                retired_delayed_edges=[[3, 1], [2, 0]], retained_when_above_floor=True,
                dag_sequence_max_abs_diff=float((full - streamed).abs().max()))


if __name__ == "__main__":
    print(verify())
