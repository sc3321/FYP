# llama.cpp integration

`phaseguard-server.patch` applies to llama.cpp commit
`27d9ed839713e31c7a0ba45e342109a04549834f` (the commit in report §7.2.1) and
reproduces, byte for byte, the instrumented `tools/server/server-context.cpp`
that used to be vendored in `llama_validation/debug/server/`. It also adds two
CMake lines so `server-context` links the `phaseGuard` library.

`build_llama.sh` clones llama.cpp into `third_party/llama.cpp`, checks out the
commit, applies the patch, symlinks `tools/phaseGuard -> phaseguard/` and builds
`llama-server`.

## What the patch changes

The instrumentation (report §6.1.1):

- `classify_task()` / `classify_granularity()` read `GPU_PHASE_WORKLOAD_CLASS`
  and `GPU_PHASE_GRANULARITY`.
- `LLAMA_REQUEST`: `phaseBegin` when a completion task is launched,
  `phaseEnd` via `release_slot_with_phase_end()` on every release path the
  thesis build covered.
- `LLAMA_DECODE`: a `phaseGuard` scope around `llama_decode` (observable only,
  `usePolicy=false`).

**Upstream reverts.** The vendored file was based on a slightly older
upstream `server-context.cpp` than 27d9ed83 (before PRs #23861 and #23884, both
merged 30 May–1 Jun 2026). Every other server file matched 27d9ed83 exactly.
To reproduce the binary the thesis ran, the patch therefore also reverts, in
this one file only:

- `server_n_outputs_max()` and the `n_outputs_max` settings (#23861)
- sending SSE headers when a slot starts (`is_begin`, #23884)

Neither touches the phase logic. When forward-porting to a newer llama.cpp,
drop those hunks and keep only the instrumentation.
