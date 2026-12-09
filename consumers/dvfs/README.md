# DVFS consumer

A daemon that polls the phaseGuard shared-memory counters and sets the GPU
power limit through NVML (e.g. high cap while LC work is active, low cap when
only BE work runs). This is the REACH 2026 poster work, after the thesis.

```
src/, include/     daemon source (from the reach branch, see warning below)
test/              NVML power-limit setter, clock poller, sustained load kernel
scripts/           matrix runner wrapper and analysis
data/2026-08_matrix_runs/   10 A–K runs from 28–29 Aug 2026 (dvfs_log.csv per case)
analysis/          summaries produced by scripts/analyse_dvfs_runs.py
```

**Warning.** The source here is not the version that produced
`data/2026-08_matrix_runs`. It targets 300/225/175 W while every logged row is
300 W or 125 W, and `dvfsManager.cpp` uses fields `dvfsData` does not have, so
it does not compile as-is. Copy the matching source from the lab machine over
these files before building.

The daemon reads phaseGuard's `policyData` struct directly, so it must be built
against the same `phaseguard/include/memManager.h` as the instrumented servers.
With one library in the repo, that now holds by construction.
