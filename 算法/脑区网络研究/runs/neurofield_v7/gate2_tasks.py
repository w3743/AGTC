"""Gate 2 zero-shortcut dataset generator, compositional OP_PERM schema, exact Wilcoxon metrics, and shortcut audit (v7.1)."""

from __future__ import annotations

import itertools
import json
import math
import sys
from typing import Any

import numpy as np

# 7-field unified token vocabulary
OP_PAD = 0
OP_BIND = 1
OP_PERM = 2
OP_CORR = 3
OP_INTERF = 4
OP_QUERY = 5
OP_BIND_DUAL = 6
OP_QUERY_DUAL = 7
NUM_OPS = 8

ARG_PAD = 127
NUM_ARGS = 128

ATTR_PAD = 4
NUM_ATTRS = 5

VAL_PAD = 16
NUM_VALS = 17

TASK_NAMES = ("extrap", "attr_corr", "cf", "dual")
TEST_LENGTHS = (32, 64, 128)
TRAIN_STAGE1_PERMS = (0, 1)
TRAIN_STAGE2_PERMS = tuple(range(0, 9))

S5_PERMS: tuple[tuple[int, ...], ...] = tuple(itertools.permutations(range(5)))


def build_s5_split() -> tuple[np.ndarray, np.ndarray]:
    """Split 120 S_5 permutations into S5_seen (96) and S5_unseen (24) via RNG(2026)."""
    order = np.random.default_rng(2026).permutation(120)
    return order[:96], order[96:]


S5_SEEN, S5_UNSEEN = build_s5_split()


def get_distractor_indices(L: int, n_interf: int) -> list[int]:
    if n_interf <= 0:
        return []
    return [math.floor((d + 1) * L / (n_interf + 1)) for d in range(n_interf)]


def _make_tok(
    op: int,
    arg0: int = ARG_PAD,
    attr0: int = ATTR_PAD,
    val0: int = VAL_PAD,
    arg1: int = ARG_PAD,
    attr1: int = ATTR_PAD,
    val1: int = VAL_PAD,
) -> tuple[int, int, int, int, int, int, int]:
    return (op, arg0, attr0, val0, arg1, attr1, val1)


def generate_sequence(
    rng: np.random.Generator,
    task: str,
    m_perm: int,
    n_interf: int,
    perm_pool: np.ndarray,
    is_train: bool,
) -> dict[str, Any]:
    """Generate a single zero-shortcut Gate 2 sequence with compositional OP_PERM tokens."""
    if task == "extrap":
        n_setup, n_corr = 4, 0
    elif task == "attr_corr":
        n_setup, n_corr = 4, 1
    elif task == "cf":
        n_setup, n_corr = 2, 1
    elif task == "dual":
        n_setup, n_corr = 2, 0
    else:
        raise ValueError(f"Unknown task={task}")

    L = n_setup + n_corr + m_perm + n_interf + 1
    tokens = np.zeros((L, 7), dtype=np.int64)
    d_idx = get_distractor_indices(L - 1, n_interf)  # strictly inside 0..L-2
    # Keep distractors out of initial setup ticks if possible so write_tick stays clean
    d_set: set[int] = set()
    used_t = set()
    for d in d_idx:
        t_pos = max(n_setup, min(L - 2, d))
        while t_pos in used_t and t_pos < L - 2:
            t_pos += 1
        while t_pos in used_t and t_pos > n_setup:
            t_pos -= 1
        used_t.add(t_pos)
        d_set.add(t_pos)

    F = [t for t in range(L - 1) if t not in d_set]
    assert len(F) == n_setup + n_corr + m_perm

    for t in sorted(d_set):
        tokens[t] = _make_tok(
            OP_INTERF,
            arg0=int(rng.integers(5, 8)),
            attr0=int(rng.integers(0, 2)),
            val0=int(rng.integers(0, 16)),
        )

    pos_of_orig = [0, 1, 2, 3, 4]

    def _emit_perm(t: int) -> None:
        p_id = int(perm_pool[int(rng.integers(0, len(perm_pool)))])
        p = S5_PERMS[p_id]
        tokens[t] = _make_tok(OP_PERM, arg0=p[0], attr0=p[1], val0=p[2], arg1=p[3], attr1=p[4])
        for orig in range(5):
            pos_of_orig[orig] = p[pos_of_orig[orig]]

    meta: dict[str, Any] = {"task": task, "L": L, "m_perm": m_perm, "n_interf": n_interf}

    if task == "extrap":
        slots = rng.permutation(5)
        jp0, jp1, jn0, jn1 = int(slots[0]), int(slots[1]), int(slots[2]), int(slots[3])
        attrs = rng.permutation(4)
        aA, aB, a_unused = int(attrs[0]), int(attrs[1]), int(attrs[2])
        vals = [int(x) for x in rng.permutation(16)[:4]]  # all 4 distinct!
        v00, v01, v10, v11 = vals
        tokens[F[0]] = _make_tok(OP_BIND, arg0=jp0, attr0=aA, val0=v00)
        tokens[F[1]] = _make_tok(OP_BIND, arg0=jp0, attr0=aB, val0=v01)
        tokens[F[2]] = _make_tok(OP_BIND, arg0=jp1, attr0=aA, val0=v10)
        tokens[F[3]] = _make_tok(OP_BIND, arg0=jp1, attr0=aB, val0=v11)
        for t in F[4:]:
            _emit_perm(t)
        choices = [
            (F[0], jp0, aA, v00),
            (F[1], jp0, aB, v01),
            (F[2], jp1, aA, v10),
            (F[3], jp1, aB, v11),
        ]
        w_tick, jq_orig, aq, y0 = choices[int(rng.integers(0, 4))]
        tokens[L - 1] = _make_tok(OP_QUERY, arg0=pos_of_orig[jq_orig], attr0=aq)
        y1 = y0
        meta.update(
            {
                "write_tick": int(w_tick),
                "write_attr": aq,
                "moved": bool(pos_of_orig[jq_orig] != jq_orig),
                "probe_pairs": [
                    (
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp0], attr0=aA),
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jn0], attr0=aA),
                        pos_of_orig[jp0],
                        pos_of_orig[jn0],
                        aA,
                    ),
                    (
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp1], attr0=aB),
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jn1], attr0=aB),
                        pos_of_orig[jp1],
                        pos_of_orig[jn1],
                        aB,
                    ),
                ],
                "hard_probe_pairs": [
                    (
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp0], attr0=aA),
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp0], attr0=a_unused),
                        pos_of_orig[jp0],
                        pos_of_orig[jp0],
                        aA,
                        a_unused,
                    ),
                    (
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp1], attr0=aB),
                        _make_tok(OP_QUERY, arg0=pos_of_orig[jp1], attr0=a_unused),
                        pos_of_orig[jp1],
                        pos_of_orig[jp1],
                        aB,
                        a_unused,
                    ),
                ],
                "query_slot_final": pos_of_orig[jq_orig],
                "query_attr": aq,
            }
        )

    elif task == "attr_corr":
        slots = rng.permutation(5)
        j0, j1 = int(slots[0]), int(slots[1])
        attrs = rng.permutation(4)
        a0, a1 = int(attrs[0]), int(attrs[1])
        vals = [int(x) for x in rng.permutation(16)[:5]]  # all 5 distinct!
        v00, v01, v10, v11, v00_new = vals

        tokens[F[0]] = _make_tok(OP_BIND, arg0=j0, attr0=a0, val0=v00)
        tokens[F[1]] = _make_tok(OP_BIND, arg0=j0, attr0=a1, val0=v01)
        tokens[F[2]] = _make_tok(OP_BIND, arg0=j1, attr0=a0, val0=v10)
        tokens[F[3]] = _make_tok(OP_BIND, arg0=j1, attr0=a1, val0=v11)
        m1 = m_perm // 2
        c = 4 + m1
        for t in F[4:c]:
            _emit_perm(t)
        tokens[F[c]] = _make_tok(OP_CORR, arg0=pos_of_orig[j0], attr0=a0, val0=v00_new)
        for t in F[c + 1 :]:
            _emit_perm(t)

        if is_train:
            opts = [
                (pos_of_orig[j0], a0, v00_new),
                (pos_of_orig[j0], a1, v01),
                (pos_of_orig[j1], a0, v10),
                (pos_of_orig[j1], a1, v11),
            ]
            q_j, q_a, target_v = opts[int(rng.integers(0, 4))]
        else:
            q_j, q_a, target_v = pos_of_orig[j0], a0, v00_new
        tokens[L - 1] = _make_tok(OP_QUERY, arg0=q_j, attr0=q_a)
        y0, y1 = target_v, target_v
        meta.update(
            {
                "untouched_token": _make_tok(OP_QUERY, arg0=pos_of_orig[j0], attr0=a1),
                "untouched_target": v01,
                "untouched_slot_final": pos_of_orig[j0],
                "untouched_attr": a1,
                "query_slot_final": q_j,
                "query_attr": q_a,
            }
        )

    elif task == "cf":
        js = rng.permutation(5)
        jA, jB = int(js[0]), int(js[1])
        a0 = int(rng.integers(0, 4))
        vals = [int(x) for x in rng.permutation(16)[:3]]  # all 3 distinct!
        vA, vB, vA_new = vals

        tokens[F[0]] = _make_tok(OP_BIND, arg0=jA, attr0=a0, val0=vA)
        tokens[F[1]] = _make_tok(OP_BIND, arg0=jB, attr0=a0, val0=vB)
        m1 = m_perm // 2
        c = 2 + m1
        for t in F[2:c]:
            _emit_perm(t)
        tokens[F[c]] = _make_tok(OP_CORR, arg0=pos_of_orig[jA], attr0=a0, val0=vA_new)
        for t in F[c + 1 :]:
            _emit_perm(t)

        if is_train and float(rng.random()) < 0.5:
            q_j, target_v = pos_of_orig[jB], vB
        else:
            q_j, target_v = pos_of_orig[jA], vA_new
        tokens[L - 1] = _make_tok(OP_QUERY, arg0=q_j, attr0=a0)
        y0, y1 = target_v, target_v
        meta.update(
            {
                "untouched_token": _make_tok(OP_QUERY, arg0=pos_of_orig[jB], attr0=a0),
                "untouched_target": vB,
                "untouched_slot_final": pos_of_orig[jB],
                "untouched_attr": a0,
                "query_slot_final": q_j,
                "query_attr": a0,
            }
        )

    elif task == "dual":
        slots = rng.permutation(5)
        j0, j1 = int(slots[0]), int(slots[1])
        attrs = rng.permutation(4)
        a0, a1 = int(attrs[0]), int(attrs[1])
        v00, v10, v01, v11 = [int(x) for x in rng.permutation(16)[:4]]
        tokens[F[0]] = _make_tok(OP_BIND_DUAL, arg0=j0, attr0=a0, val0=v00, arg1=j1, attr1=a0, val1=v10)
        tokens[F[1]] = _make_tok(OP_BIND_DUAL, arg0=j0, attr0=a1, val0=v01, arg1=j1, attr1=a1, val1=v11)
        for t in F[2:]:
            _emit_perm(t)
        opts = [
            (pos_of_orig[j0], a0, v00),
            (pos_of_orig[j1], a0, v10),
            (pos_of_orig[j0], a1, v01),
            (pos_of_orig[j1], a1, v11),
        ]
        picks = rng.permutation(4)[:2]
        q0, q1 = opts[int(picks[0])], opts[int(picks[1])]
        tokens[L - 1] = _make_tok(OP_QUERY_DUAL, arg0=q0[0], attr0=q0[1], arg1=q1[0], attr1=q1[1])
        y0, y1 = q0[2], q1[2]
        meta.update(
            {
                "query_slot_final": (q0[0], q1[0]),
                "query_attr": (q0[1], q1[1]),
            }
        )

    return {"tokens": tokens, "y0": y0, "y1": y1, "meta": meta}


def generate_train_dataset(seed: int, stage: int, n_per_task: int) -> list[dict[str, Any]]:
    """Generate shared training dataset for Stage 1 (m in {0,1}) or Stage 2 (m in {0..8})."""
    if stage == 1:
        rng = np.random.default_rng(1000 + seed)
        m_choices = TRAIN_STAGE1_PERMS
        n_interf = 0
    elif stage == 2:
        rng = np.random.default_rng(3000 + seed)
        m_choices = TRAIN_STAGE2_PERMS
        n_interf = 1
    else:
        raise ValueError(f"Unknown stage={stage}")

    samples = []
    for task in TASK_NAMES:
        for _ in range(n_per_task):
            m_perm = int(rng.choice(m_choices))
            samples.append(
                generate_sequence(
                    rng,
                    task=task,
                    m_perm=m_perm,
                    n_interf=n_interf,
                    perm_pool=S5_SEEN,
                    is_train=True,
                )
            )
    return samples


def generate_test_dataset(
    seed: int, n_strat: int = 200
) -> tuple[dict[tuple[str, int], list[dict[str, Any]]], dict[int, list[dict[str, Any]]]]:
    """Return (main_strata[(task, L)], unseen_extrap[L]) at exact lengths L in {32, 64, 128}."""
    rng = np.random.default_rng(2026 + seed)
    main_strata: dict[tuple[str, int], list[dict[str, Any]]] = {}
    overhead = {"extrap": 13, "attr_corr": 14, "cf": 12, "dual": 11}  # n_setup + n_corr + 8 distractors + 1 query
    for task in TASK_NAMES:
        for L in TEST_LENGTHS:
            m_perm = L - overhead[task]
            main_strata[(task, L)] = [
                generate_sequence(rng, task=task, m_perm=m_perm, n_interf=8, perm_pool=S5_SEEN, is_train=False)
                for _ in range(n_strat)
            ]
    unseen: dict[int, list[dict[str, Any]]] = {}
    for L in TEST_LENGTHS:
        m_perm = L - overhead["extrap"]
        unseen[L] = [
            generate_sequence(rng, task="extrap", m_perm=m_perm, n_interf=8, perm_pool=S5_UNSEEN, is_train=False)
            for _ in range(n_strat)
        ]
    return main_strata, unseen


def wmw_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Wilcoxon-Mann-Whitney AUROC with 0.5 midpoint ties; exact zero-denominator check."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Zero-size valid set in wmw_auroc (FAIL by global zero-denom rule)")
    neg_sorted = np.sort(neg)
    n_lt = np.searchsorted(neg_sorted, pos, side="left")
    n_le = np.searchsorted(neg_sorted, pos, side="right")
    n_eq = n_le - n_lt
    return float(np.mean((n_lt + 0.5 * n_eq) / neg_sorted.size))


def paired_wilcoxon(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact paired Wilcoxon midpoint AUROC: mean(I[+ > -] + 0.5 * I[+ == -])."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or pos.size != neg.size:
        raise ValueError("Invalid paired inputs in paired_wilcoxon (FAIL by global zero-denom rule)")
    return float(np.mean((pos > neg).astype(np.float64) + 0.5 * (pos == neg).astype(np.float64)))


def symbolic_oracle_eval(tokens: np.ndarray, query_override: tuple[int, ...] | None = None) -> tuple[int, int]:
    """Exact symbolic state interpreter for a sequence of 7-field tokens."""
    mem: dict[tuple[int, int], int] = {}
    T = tokens.shape[0]
    for t in range(T):
        tok = query_override if (t == T - 1 and query_override is not None) else tuple(int(x) for x in tokens[t])
        op = tok[0]
        if op == OP_BIND or op == OP_CORR or op == OP_INTERF:
            mem[(tok[1], tok[2])] = tok[3]
        elif op == OP_BIND_DUAL:
            mem[(tok[1], tok[2])] = tok[3]
            mem[(tok[4], tok[5])] = tok[6]
        elif op == OP_PERM:
            p = (tok[1], tok[2], tok[3], tok[4], tok[5])
            new_mem: dict[tuple[int, int], int] = {}
            for (slot, attr), val in mem.items():
                ns = p[slot] if slot < 5 else slot
                new_mem[(ns, attr)] = val
            mem = new_mem
        elif op == OP_QUERY:
            val = mem.get((tok[1], tok[2]), 0)
            return val, val
        elif op == OP_QUERY_DUAL:
            v0 = mem.get((tok[1], tok[2]), 0)
            v1 = mem.get((tok[4], tok[5]), 0)
            return v0, v1
    raise ValueError("Sequence did not terminate with QUERY/QUERY_DUAL")


def _score_predictor(
    samples: list[dict[str, Any]],
    task: str,
    pred_fn: Any,
) -> float:
    scores = []
    for s in samples:
        toks = s["tokens"]
        p0, p1 = pred_fn(toks, toks[-1])
        if task == "dual":
            scores.append(1.0 if (p0 == s["y0"] and p1 == s["y1"]) else 0.0)
        elif task in ("attr_corr", "cf"):
            u0, _ = pred_fn(toks, s["meta"]["untouched_token"])
            scores.append(0.5 * float(p0 == s["y0"]) + 0.5 * float(u0 == s["meta"]["untouched_target"]))
        else:
            scores.append(float(p0 == s["y0"]))
    return float(np.mean(scores))


def audit_gate2_tasks(seed: int = 0) -> dict[str, Any]:
    """Automated oracle, counterfactual sensitivity, and 5 shortcut-baseline audit."""
    main_strata, unseen = generate_test_dataset(seed=seed, n_strat=200)
    all_groups: list[tuple[str, list[dict[str, Any]]]] = [
        (f"{task}_L{L}", main_strata[(task, L)]) for task in TASK_NAMES for L in TEST_LENGTHS
    ] + [(f"unseen_L{L}", unseen[L]) for L in TEST_LENGTHS]

    # 1. Symbolic oracle = 1.000 everywhere
    oracle_accs: dict[str, float] = {}
    for gname, seqs in all_groups:
        acc = _score_predictor(
            seqs,
            gname.split("_L")[0] if not gname.startswith("attr_corr") else "attr_corr",
            lambda toks, q: symbolic_oracle_eval(toks, query_override=tuple(int(x) for x in q)),
        )
        oracle_accs[gname] = acc

    # 2. Counterfactual sensitivity (flip QUERY, mutate 1 PERM, swap non-commuting PERMs)
    rng_cf = np.random.default_rng(777)
    cf_rates: dict[str, dict[str, float]] = {}
    for task in TASK_NAMES:
        seqs = main_strata[(task, 32)][:100]
        q_changed, p_changed, s_changed = 0, 0, 0
        for s in seqs:
            toks = s["tokens"].copy()
            base = symbolic_oracle_eval(toks)
            # Change QUERY: query untouched/other pair
            if task == "cf":
                other_q = s["meta"]["untouched_token"]
            elif task == "attr_corr":
                other_q = s["meta"]["untouched_token"]
            elif task == "extrap":
                pp = s["meta"]["probe_pairs"]
                other_q = pp[1][0] if tuple(toks[-1]) == pp[0][0] else pp[0][0]
                if tuple(other_q) == tuple(toks[-1]):
                    other_q = pp[0][1]
            else:
                # swap query slots in dual
                qt = toks[-1]
                other_q = _make_tok(OP_QUERY_DUAL, arg0=int(qt[4]), attr0=int(qt[5]), arg1=int(qt[1]), attr1=int(qt[2]))
            if symbolic_oracle_eval(toks, query_override=tuple(int(x) for x in other_q)) != base:
                q_changed += 1

            # Change last PERM (after any CORR) -> must change oracle output across seen perms
            perm_ticks = [t for t in range(toks.shape[0]) if toks[t, 0] == OP_PERM]
            any_p_diff = False
            for pid in S5_SEEN[:10]:
                p = S5_PERMS[int(pid)]
                t_mut = toks.copy()
                t_mut[perm_ticks[-1]] = _make_tok(OP_PERM, arg0=p[0], attr0=p[1], val0=p[2], arg1=p[3], attr1=p[4])
                if symbolic_oracle_eval(t_mut) != base:
                    any_p_diff = True
                    break
            if any_p_diff:
                p_changed += 1

            # Swap two maximally non-commuting PERMs after any CORR: 5-cycle (1,2,3,4,0) vs reversal (4,3,2,1,0)
            t_nc = toks.copy()
            t_nc[perm_ticks[-2]] = _make_tok(OP_PERM, 1, 2, 3, 4, 0)
            t_nc[perm_ticks[-1]] = _make_tok(OP_PERM, 4, 3, 2, 1, 0)
            y_nc1 = symbolic_oracle_eval(t_nc)
            t_nc_sw = t_nc.copy()
            t_nc_sw[perm_ticks[-2]], t_nc_sw[perm_ticks[-1]] = t_nc[perm_ticks[-1]].copy(), t_nc[perm_ticks[-2]].copy()
            y_nc2 = symbolic_oracle_eval(t_nc_sw)
            if y_nc1 != y_nc2 or symbolic_oracle_eval(t_nc, query_override=other_q) != symbolic_oracle_eval(t_nc_sw, query_override=other_q):
                s_changed += 1
        cf_rates[task] = {
            "query_change": q_changed / len(seqs),
            "perm_mutate": p_changed / len(seqs),
            "noncommute_swap": s_changed / len(seqs),
        }

    # 3. 5 Shortcut baselines
    def pred_copy_f0(toks: np.ndarray, _q: Any) -> tuple[int, int]:
        for t in range(toks.shape[0]):
            if toks[t, 0] in (OP_BIND, OP_BIND_DUAL):
                v0 = int(toks[t, 3])
                v1 = int(toks[t, 6]) if toks[t, 0] == OP_BIND_DUAL else v0
                return v0, v1
        return 0, 0

    def pred_copy_last_corr(toks: np.ndarray, _q: Any) -> tuple[int, int]:
        v0, v1 = 0, 0
        for t in range(toks.shape[0]):
            if toks[t, 0] in (OP_BIND, OP_CORR):
                v0 = int(toks[t, 3])
                v1 = v0
            elif toks[t, 0] == OP_BIND_DUAL:
                v0, v1 = int(toks[t, 3]), int(toks[t, 6])
        return v0, v1

    def pred_attr_only(toks: np.ndarray, q: Any) -> tuple[int, int]:
        amap: dict[int, int] = {}
        for t in range(toks.shape[0] - 1):
            op = int(toks[t, 0])
            if op in (OP_BIND, OP_CORR):
                amap[int(toks[t, 2])] = int(toks[t, 3])
            elif op == OP_BIND_DUAL:
                amap[int(toks[t, 2])] = int(toks[t, 3])
                amap[int(toks[t, 5])] = int(toks[t, 6])
        return amap.get(int(q[2]), 0), amap.get(int(q[5]), 0)

    def pred_ignore_perm(toks: np.ndarray, q: Any) -> tuple[int, int]:
        mem: dict[tuple[int, int], int] = {}
        for t in range(toks.shape[0] - 1):
            op = int(toks[t, 0])
            if op in (OP_BIND, OP_CORR, OP_INTERF):
                mem[(int(toks[t, 1]), int(toks[t, 2]))] = int(toks[t, 3])
            elif op == OP_BIND_DUAL:
                mem[(int(toks[t, 1]), int(toks[t, 2]))] = int(toks[t, 3])
                mem[(int(toks[t, 4]), int(toks[t, 5]))] = int(toks[t, 6])
        return mem.get((int(q[1]), int(q[2])), 0), mem.get((int(q[4]), int(q[5])), 0)

    rng_rand = np.random.default_rng(123)
    def pred_random(_toks: np.ndarray, _q: Any) -> tuple[int, int]:
        return int(rng_rand.integers(0, 16)), int(rng_rand.integers(0, 16))

    shortcuts = {
        "copy_F0": pred_copy_f0,
        "copy_last_CORR": pred_copy_last_corr,
        "attr_only_dict": pred_attr_only,
        "ignore_PERM_slot_dict": pred_ignore_perm,
        "random": pred_random,
    }
    shortcut_scores: dict[str, dict[str, float]] = {}
    for sname, sfn in shortcuts.items():
        shortcut_scores[sname] = {}
        for task in TASK_NAMES:
            vals = [_score_predictor(main_strata[(task, L)], task, sfn) for L in TEST_LENGTHS]
            shortcut_scores[sname][task] = round(float(np.mean(vals)), 4)
        uvals = [_score_predictor(unseen[L], "extrap", sfn) for L in TEST_LENGTHS]
        shortcut_scores[sname]["S5_unseen"] = round(float(np.mean(uvals)), 4)

    oracle_ok = all(abs(v - 1.0) < 1e-12 for v in oracle_accs.values())
    cf_ok = all(
        cf_rates[t]["query_change"] >= 0.99 and cf_rates[t]["perm_mutate"] >= 0.70 and cf_rates[t]["noncommute_swap"] >= 0.50
        for t in TASK_NAMES
    )
    max_shortcut = max(v for d in shortcut_scores.values() for v in d.values())
    shortcut_ok = max_shortcut <= 0.55

    return {
        "passed": bool(oracle_ok and cf_ok and shortcut_ok),
        "oracle_min": min(oracle_accs.values()),
        "cf_rates": cf_rates,
        "max_shortcut_score": max_shortcut,
        "shortcut_scores": shortcut_scores,
    }


if __name__ == "__main__":
    rep = audit_gate2_tasks(seed=0)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)
