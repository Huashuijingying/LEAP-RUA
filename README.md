# LEAP-Agent

A minimal LEAP-style harness: the model writes a Lean action family, a
solver searches plans inside it, the Lean checker certifies a plan, and the
executor runs it in a LIBERO-PRO scene.

## Layout

- `lean/` - Lean 4 action family (`Scene`, `Plan`, `Params`, rows) and the
  `check` binary that prints `ROW <name> <lower>` lines.
- `leap/` - beliefs, checker driver, solver, plan builder.
- `perception/` - mock depth/instance segmentation front end and its
  calibration (stands in for DA3/SAM3).
- `harness/` - agent state machine, LLM formalizer, executor, video renderer.

## Configuration

No endpoint or key is stored in the repository. Set:

```
LEAP_LLM_BASE   OpenAI-compatible base URL
LEAP_LLM_KEY    API key
LEAP_LLM_MODEL  model name (optional)
```

Simulator and benchmark data are not part of this repository; point
`LIBERO_CONFIG_PATH` / `PYTHONPATH` at a local LIBERO-PRO checkout.
