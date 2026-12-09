# Chapter 7 microbenchmarks (frozen)

Synthetic LC / BE-long / BE-chunked GPU workers used for the first policy
comparisons and the §7.2.7 microbenchmark check.

These build against `phaseguard_v1/`, the first version of the library. Its API
differs from `phaseguard/` (string priorities, `phaseEnd()` with no id), so the
copy is kept here, frozen, to keep the experiments reproducible. Do not fix
bugs here; fix them in `phaseguard/`.

- `firstTest/`: first smoke test
- `testbench/`: GPU worker and strace analysis ("week 2" runs)
- `policyWorkload/`: first three-way comparison (none / naive / proper)
- `completedPolicyWorkload/Evaluation/`: backoff sweep (5–100 ms) and worker
  scaling. `out_*/analysis/` keeps the summary CSVs; plots are in `plots/`.
  Raw run output is in the `thesis-submitted` tag.
