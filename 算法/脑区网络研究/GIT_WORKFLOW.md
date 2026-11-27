# Git workflow for brain research

`main` at `c5129852` is the repository base for this handoff. `brain/archive-milestones` archives the research snapshot and carries the four `exp/*` milestone tags. `brain/main` starts at that archive and records [EdgeSelfGen-Scale as the selected research backbone](ARCHITECTURE_DECISION.md). Branch new `brain/exp-*` work from `brain/main`. The future `brain/vehicle-rk3588` branch starts from the selected backbone when vehicle integration begins and follows the board gates in [AGENTS.md](../../AGENTS.md).

## Local worktrees and GPU ownership

| Working directory | Branch | Use |
| --- | --- | --- |
| `C:\pinoeer\AGTC` | `brain/main` | Architecture, reviews and integration |
| `C:\pinoeer\AGTC-wt-n1x` | `brain/exp-preddelta-fair` | Local WSL2 N1X. Matched-aux and zero-aux PredDelta, PredCode OOD anchors, and isolated per-group Delta-Rule slots. |
| `C:\pinoeer\AGTC-wt-5070ti` | `brain/exp-adversarial-stress` | Local source handoff for the remote RTX 5070 Ti runner. Indistinguishable physical statistics, sparse/delayed/10%-noisy feedback, and symmetric zero-prior timescales. |
| Create a separate worktree when needed | `brain/exp-diff-routing` | Entmax and intra-column selective SSM comparisons against Top-K + STE. |

Use one branch per worktree. The Windows checkouts share `AGTC\.git`. Run the N1X experiment from `/mnt/c/pinoeer/AGTC-wt-n1x/算法/脑区网络研究` inside WSL2. For Git and LFS operations there, Windows Git and Git LFS are available through WSL interop if Linux Git LFS is missing.

For a run on a separate RTX machine, use its own local checkout. Transfer a Git bundle of the exact exploration ref through the approved transfer path. A bundle carries Git refs and blobs. Synchronize any required LFS objects, input weights or fixtures separately and verify their digests. Record the actual checkout SHA on the runner and return the compact evidence to the corresponding exploration branch.

## Run provenance and commit hygiene

- Start from a committed source tree. Before launching, capture the full `git rev-parse HEAD` SHA, branch, Git status, exact command, configuration, seeds, inputs and their digests, software versions, and hardware in the run's provenance. Record comparable baseline and candidate SHAs and evidence per [AGENTS.md §5](../../AGENTS.md).
- Scope research commits to `算法/脑区网络研究/`. Track source, reports under `runs/**/README.md`, figures under `runs/`, and compact audit, summary, verification, environment and gate JSONs. Preserve the repository's Git LFS policy for PNGs. Review staged file names and materialized sizes. Keep each JSON below 2 MB and raw sample or timing arrays local.
- Keep weights and checkpoints (`.pt`, `.bin`, `.ftbin`), native binaries (`.exe`, extensionless benchmarks), logs (`.log`), and caches on the device where they are generated. A fresh worktree needs locally available or regenerated inputs for a rerun. A report can refer to local artifacts that Git ignores.
- Use `git status -sb`, `git diff --cached --stat`, and `git worktree list` before committing or handing off. Keep integration commits on the research branches for user review.
