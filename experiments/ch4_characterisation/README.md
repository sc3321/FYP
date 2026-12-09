# Chapter 4: what the OS can see (frozen)

Source, scripts and summary results for the mechanism characterisation on the
RTX 4080 machine. See the table in the top-level README for the section each
folder supports.

- `hip_exp/syscall_tracing/`: §4.2–4.3 harness. `results/artifacts/` keeps the
  summary plots and statistics.
- `hip_exp/hip_cpu_only/`: the same harness on the early ARM VM with HIP-CPU.
- `phase2/models/testbenches/`: the six levers of §4.4.
- `benchmarks/`, `phase2/models/testbenches/2_kernel`, `phase2/models/hf.py`:
  early exploration, not in the report.

Raw strace logs, per-run plots and the Nsight traces for §4.4.2
(`rep_sub_*.nsys-rep`) are in the `thesis-submitted` tag.
