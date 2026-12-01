# CLAUDE.md

- Engineering rules: `AGENTS.md` (applies in full).
- Project scope, decisions, prior art, lessons from the predecessor (DRIGS),
  architecture, test invariants, experiments and milestones:
  **`PROJECT_CONTEXT.md`. Read it before the first substantive change in a
  session.** Keep it updated in place as decisions are made; don't create a
  second planning document.

Non-negotiables (details in PROJECT_CONTEXT.md §4):
- Every reported number states hardware, simulated vs. real mode, code path,
  seeds and spread. Never call a simulated result a hardware result.
- Benchmarks run through the real code path; simulation and network modes
  differ only in the Transport.
- README lists only implemented, tested features.
- Local machine has no GPU: tests and simulation mode must run on CPU.
  T4s (Kaggle/Colab) have no bf16, so use fp16 + GradScaler.
- Run tests with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1` (a ROS pytest plugin on
  this machine breaks collection).
- Auth fails closed; never unpickle network input.
