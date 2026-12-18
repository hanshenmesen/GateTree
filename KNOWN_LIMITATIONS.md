# Framework scope

The coding runner expects a caller-provided, isolated execution environment per branch. It uses the coding action and observation conventions in [the worker](src/agents/swebench_implementer_agent.py) and [the execution loop](src/runners/implementer_runner.py). The release excludes dataset loaders, benchmark adapters, grading scripts and run data.

## Planner timeout recovery

The default pair has branch IDs `conservative` and `exploratory`. Custom branch profiles can use IDs such as `conservative:0`. The deterministic planner-timeout fallback in [solver_thread.py](src/runners/solver_thread.py) checks for the exact ID `conservative`, so a custom conservative branch can receive the alternative recovery instruction on timeout. Normal worker strategy selection uses `worker_profile` separately.
