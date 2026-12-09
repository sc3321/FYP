# phaseGuard: application-declared GPU phases for OS-level coordination

Code and data for my MEng final-year project (Imperial College London, submitted
12 June 2026), and the DVFS follow-up work presented at REACH 2026.

The idea: GPU applications declare coarse *phases* (e.g. "LC request", "BE long
job") through a small library. Phase counts live in a shared-memory region that
any process on the node can read, so a policy (Chapter 5–6) or another consumer
such as a DVFS daemon can coordinate co-located GPU workloads without access to
driver internals.

## Layout

```
phaseguard/            The library. One copy; every fix goes here.
integrations/
  llama.cpp/           Patch for llama.cpp's server + build script (pinned commit)
  preload/             LD_PRELOAD interceptor (annotation without source changes)
consumers/
  dvfs/                DVFS daemon that reads phase counts and sets GPU power caps
tools/ebpf/            libbpf syscall tracer used in the chapter 7 OS-level analysis
experiments/
  ch4_characterisation/  What the OS can see (frozen)
  ch7_microbench/        Synthetic LC/BE workloads (frozen, built on phaseguard_v1/)
  ch7_llama/             A–K llama.cpp matrix: runners, analysis, report figures
docs/                  Design spec (Spec.md) and planning notes
config.env             All machine-specific paths. Override in config.local.env
```

## Where each part of the report lives

| Report | What | Path |
|---|---|---|
| §4.2–4.3 | Configurable strace harness, Phase 1 on the RTX 4080 | `experiments/ch4_characterisation/hip_exp/syscall_tracing` |
| §4.4.1 | Synchronisation topology | `.../phase2/models/testbenches/isolation_exps/syncVariation` |
| §4.4.2 | Submission topology (1 / 100 / 10,000 launches) | `.../isolation_exps/subVariation` |
| §4.4.3 | Allocation lifetime (Table 4.1) | `.../isolation_exps/allocLifetimeVariation` |
| §4.4.4 | Launch granularity under CPU burners | `.../testbenches/schedulerExploration` |
| §4.4.5 | Context initialisation | `.../isolation_exps/contextCreation` |
| §4.4.6 | Multi-process sharing | `.../isolation_exps/multiProcess` |
| Ch 5 | Design spec | `docs/Spec.md` |
| Ch 6 | Library | `phaseguard/` |
| §6.1.1 | llama.cpp instrumentation sites (`LLAMA_REQUEST`, `LLAMA_DECODE`) | `integrations/llama.cpp/phaseguard-server.patch` |
| §6.3.4 | Case D diagnostic | `experiments/ch7_llama/scripts/run_case_d_diagnostic.sh` |
| §7.2.2 / §7.2.4 | A–K matrix, 30 replicates | `experiments/ch7_llama/scripts/run_llama_phase_matrix.sh`, `run_x_llama_phase_matrices.sh` |
| §7.2.3 / §7.5 | eBPF-traced matrix, futex wake cohorts | `ebp_run_llama_phase_matrix.sh`, `lc_syscall_distro.py`, `v2LcSyscall.py`, `tools/ebpf/syscallTrace` |
| §7.2.7 | Microbenchmark check (backoff sweep, worker scaling) | `experiments/ch7_microbench/completedPolicyWorkload/Evaluation` |
| §7.3 | Overhead, Table 7.1 | `run_overhead_matrix.sh`, `analyse_overhead.py` |
| §7.6 | Pooled percentiles and bootstrap intervals | `aggregate_llama_runs(_pooled).py` |
| Figs 7.1–7.5 | Chapter 7 figures | `experiments/ch7_llama/scripts/lc_plots.py` → `experiments/ch7_llama/figures/` |
| §6.6 / §9 | LD_PRELOAD vs source annotation (after submission) | `integrations/preload`, `runCorrelation.sh`, `analyzeCorrelation.py`, `experiments/ch7_llama/correlation_analysis/` |
| §8.3.3 | DVFS consumer (after submission, REACH poster) | `consumers/dvfs` |

### The A–K cases

Two llama-server processes on one Titan X (Pascal), both serving
Qwen2.5-0.5B-Instruct Q4_K_M. Policy cases use `POLICY_MODE=CAP`,
`MAX_BE_LONG=0`, `BE_DELAY_US=5000`.

- **A, B, I**: baselines (LC alone, BE-long alone, continuous LC alone)
- **C / D**: BE-long first, then LC; no policy / policy
- **E / F**: BE-short negative control
- **G / H**: long LC request first (two variables change; not relied on)
- **J / K**: 4 LC requests in flight + BE-long. Headline result

## Building

```bash
cp config.env config.local.env   # optional: edit paths for this machine
pip install -r requirements.txt

# llama-server with phaseGuard (clones llama.cpp into third_party/)
integrations/llama.cpp/build_llama.sh
integrations/llama.cpp/build_llama.sh vanilla      # unmodified, for overhead runs

# LD_PRELOAD interceptor
integrations/preload/scripts/build.sh

# DVFS daemon (needs NVML)
consumers/dvfs/build_dvfs.sh daemon

# eBPF tracer (needs clang, bpftool, libbpf)
make -C tools/ebpf/syscallTrace
```

Download the model to `models/qwen2.5-0.5b-instruct-q4_k_m.gguf` (or set `MODEL`).

## Snapshots and raw data

- Tag **`thesis-submitted`**: the repo exactly as it was when the report was
  submitted, including every raw run, binary and nsys trace that is no longer
  tracked on `main`.
- Tag **`reach-poster`**: tip of the old `reach` branch (DVFS work for REACH).
- To get any removed file back: `git checkout thesis-submitted -- <old/path>`.

Raw run output (`**/runs/`, `**/out/`) is gitignored. Back it up outside git.

## Known gaps

- **DVFS source**: `consumers/dvfs/src` is the version from the `reach`
  branch. It is older than the binary that produced the Aug 2026 data in
  `consumers/dvfs/data/` (it targets 300/225/175 W, the data only shows 300/125 W)
  and does not compile as-is. The matching source is on the lab machine.
- **DVFS hooks in the matrix runner**: `run_dvfs_llama_matrix.sh` expects
  `run_llama_phase_matrix.sh` to start/stop the daemon per case. The committed
  runner has no DVFS code; the version that ran is on the lab machine.
- **llama.cpp matrix raw data** (`llama_validation/runs/` on the lab machine)
  was never committed. Only the derived figures and summary CSV are here.
- **Licence**: none chosen yet.
