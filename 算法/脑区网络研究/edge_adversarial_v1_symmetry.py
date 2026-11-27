"""Nominal-only offline training for exchangeable K=3 columns on local N1X."""
import argparse
import hashlib
import json
import math
import os
import struct
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from edge_scale_v1_model import affine_scan, sample_context

COLS, WIDTH, EDGES, ROUTE, ACTIVE = 16, 56, 32, 6, 3
NEUTRAL = math.log(.95 / .05)


class Symmetric(nn.Module):
    def __init__(self, seed):
        super().__init__()
        rng = np.random.default_rng(426241 + seed)
        self.drive = nn.Linear(48, COLS * WIDTH)
        self.head = nn.Linear(WIDTH, 10)
        self.edge = nn.Parameter(torch.empty(COLS, EDGES).normal_(std=.035))
        self.route = nn.Parameter(torch.empty(COLS, ROUTE).normal_(std=.08))
        self.route_bias = nn.Parameter(torch.empty(COLS).normal_(std=.005))
        self.logit = nn.Parameter(torch.full((COLS,), NEUTRAL))
        self.gate = nn.Parameter(torch.zeros(COLS, ROUTE))
        self.edge_rng = rng
        self.count = 8
        self.register_buffer("edges", torch.from_numpy(np.stack([
            rng.choice(WIDTH**2, EDGES, replace=False) for _ in range(COLS)])))

    def forward(self, raw, x):
        b, t, _ = raw.shape
        context = torch.cat((sample_context(raw), raw[..., 47:48],
                             raw[..., 18:31].abs().clamp_max(2.35).mean(-1, keepdim=True)), -1)
        scores = (context @ self.route.T + self.route_bias) * 4.
        probs = scores.softmax(-1)
        ids = scores.topk(ACTIVE, dim=-1).indices
        hard = torch.zeros_like(scores).scatter_(-1, ids, 1.)
        mask = hard + ACTIVE * (probs - probs.detach())
        projection = self.drive(x).reshape(b, t, COLS, WIDTH)
        edges = self.edges[:, :self.count]
        origin = (edges // WIDTH).expand(b, t, -1, -1)
        dest = (edges % WIDTH).expand_as(origin)
        drive = projection.scatter_add(-1, dest, projection.gather(-1, origin) * self.edge[:, :self.count])
        retention = torch.sigmoid(self.logit + context @ self.gate.T)
        loading = (1. - retention) * mask
        state = affine_scan((1. - loading).unsqueeze(-1), loading.unsqueeze(-1) * drive.tanh())
        normalized = state * torch.rsqrt(state.square().mean(-1, keepdim=True) + .0025)
        z = (normalized * mask.unsqueeze(-1)).sum(-2) / ACTIVE

        # Maximize I(column; observable write phase), while balancing marginal usage.
        write = raw[..., 47] > .5
        conditional = torch.stack(((probs * write[..., None]).sum((0, 1)) / write.sum().clamp_min(1),
                                   (probs * (~write)[..., None]).sum((0, 1)) / (~write).sum().clamp_min(1)))
        phase = write.float().mean()
        marginal = phase * conditional[0] + (1 - phase) * conditional[1]
        information = ((conditional * (conditional.clamp_min(1e-8) / marginal.clamp_min(1e-8)).log()).sum(-1)
                       * torch.stack((phase, 1 - phase))).sum()
        usage = hard.mean((0, 1)) / ACTIVE
        balance = (marginal * (COLS * marginal).clamp_min(1e-8).log()).sum()
        load = COLS * (usage * marginal).sum() - 1.
        return self.head(z), information, balance, load, usage

    @torch.no_grad()
    def grow(self, count):
        response = np.linalg.norm(self.drive.weight.cpu().numpy().reshape(COLS, WIDTH, 48), axis=-1)
        for col, magnitude in enumerate(response):
            score = (magnitude[:, None] * magnitude[None, :]).ravel()
            score += self.edge_rng.random(score.shape) * .004
            score[self.edges[col, :self.count].cpu().numpy()] = -np.inf
            ids = np.argsort(score)[-(count - self.count):]
            self.edges[col, self.count:count] = torch.as_tensor(ids, device=self.edges.device)
        self.edge[:, self.count:count].zero_()
        self.count = count


def export(model, path):
    def array(tensor):
        return tensor.detach().cpu().numpy().astype('<f4', copy=False).tobytes()

    with path.open('wb') as out:
        out.write(b'EDADV001')
        out.write(array(model.head.weight) + array(model.head.bias))
        for col in range(COLS):
            sl = slice(col * WIDTH, (col + 1) * WIDTH)
            for value in (model.drive.weight[sl], model.drive.bias[sl], model.route[col],
                          model.route_bias[col], model.logit[col], model.gate[col]):
                out.write(array(value))
            for index, weight in zip(model.edges[col].tolist(), model.edge[col].tolist()):
                out.write(struct.pack('<IIf', index // WIDTH, index % WIDTH, weight))


def train(seed, data_path, out, steps):
    started = time.perf_counter()
    torch.manual_seed(424003 + seed)
    rng = np.random.default_rng(430289 + seed)
    data = np.fromfile(data_path, dtype='<f4').reshape(-1, 128, 99)
    exists = data[:, :, -1] >= 0
    assert np.all(exists.sum(-1) == 1)
    queries = torch.from_numpy(exists.argmax(-1)).cuda()
    data = torch.from_numpy(data).cuda()
    model = Symmetric(seed).cuda()
    assert torch.unique(model.logit).numel() == 1 and torch.count_nonzero(model.gate) == 0
    initial_retention = model.logit.detach().sigmoid().cpu().tolist()
    optimizer = torch.optim.AdamW([{'params': [model.logit, model.gate], 'lr': .02},
                                  {'params': [p for n, p in model.named_parameters()
                                              if n not in ('logit', 'gate')]}], lr=.0025, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=.0004)
    batch = 24
    rows = torch.arange(batch, device='cuda')
    curve, pending = [], []
    growth = []
    for step in range(1, steps + 1):
        if step in (128, 256, 384):
            count = 8 + step // 16
            model.grow(count)
            growth.append(dict(step=step, edges_per_column=count))
        indices = torch.as_tensor(rng.integers(len(data), size=batch), device='cuda')
        d = data[indices]
        y, mi, balance, load, usage = model(d[..., :48], d[..., 48:96])
        q = queries[indices]
        labels = d[rows, q, -1].long()
        logits = y[rows, q, :8]
        mse = F.mse_loss(y[:, 12:, 8:], d[:, 12:, 96:98])
        ce = F.cross_entropy(logits, labels)
        loss = ce + 12 * mse - .08 * mi + .12 * balance + .25 * load
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
        optimizer.step()
        schedule.step()
        pending.append(torch.cat((torch.stack((ce, mse, (logits.argmax(-1) == labels).float().mean(), mi)), usage)).detach())
        if step % 64 == 0 or step == steps:
            stat = torch.stack(pending).mean(0).tolist()
            pending.clear()
            assert np.isfinite(stat).all()
            curve.append(dict(step=step, ce=stat[0], rmse=stat[1]**.5, recall=stat[2], mi=stat[3], usage=stat[4:]))
            print(f'zero prior seed={seed} step={step} CE={stat[0]:.4f} RMSE={stat[1]**.5:.4f} recall={stat[2]:.3f}', flush=True)
    export(model, out / f'sym_s{seed}.bin')
    np.savez_compressed(out / f'sym_s{seed}.npz', edges=model.edges.cpu().numpy(),
                        weights=model.edge.detach().cpu().numpy(),
                        projection=model.drive.weight.detach().cpu().numpy().reshape(COLS, WIDTH, 48),
                        retention=model.logit.detach().sigmoid().cpu().numpy(),
                        routing=model.route.detach().cpu().numpy(), gates=model.gate.detach().cpu().numpy())
    record = dict(seed=seed, torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  steps=steps, batch=batch, episodes=len(data), duration_s=time.perf_counter()-started,
                  dataset_sha256=hashlib.file_digest(data_path.open('rb'), 'sha256').hexdigest(),
                  initial_retention=initial_retention, initial_gate=0., curve=curve, devgrow=growth)
    (out / f'sym_train_s{seed}.json').write_text(json.dumps(record, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=640)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or 'N1X' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Local N1X required')
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    for seed in range(3):
        train(seed, args.data / f'nominal_s{seed}.bin', args.output, args.steps)


if __name__ == '__main__':
    main()
