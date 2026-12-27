# LEAP-Agent

A minimal, independent implementation of the **LEAP (Lean-as-Policy)** idea for
tabletop manipulation. Instead of predicting one robot action, the agent writes
the set of all valid actions as a Lean 4 *action family*; a solver picks a
member of that set, a Lean checker verifies the pick against the same
specification, and an executor runs it in a LIBERO-PRO scene.

This is a research prototype written to study the paradigm end to end. It is
**not** the official LEAP-Harness and is not affiliated with the LEAP authors.
The official implementation and paper are linked under [References](#references).

## Approach

The pipeline follows the four stages of LEAP:

1. **Specification (SPEC).** A language model writes `lean/Feasible/Active.lean`,
   a Lean 4 function

   ```lean
   def activeFamily (s : Scene) (p : Plan) (k : Params) : List Row
   ```

   over a shared library of physical and geometric rows (`Feasible.BowlOnPlate`).
   Quantities that perception cannot pin down are integer intervals; each row
   is a lower bound over the belief intervals, and a plan is certified when
   every row is non-negative (`lower >= 0`). The model may reuse the library
   and add task-specific rows (grasp clearance, closing width, friction, lift
   height, containment, workspace, ...).

2. **Beliefs.** Perception estimates the object (position, top, footprint,
   orientation), the target container (rim centre, rim height, opening radius)
   from a few noisy views; the per-view estimates are fused into intervals
   (median + MAD).

3. **Solve.** `leap/search.py` samples grasp poses (yaw, pitch, approach
   azimuth, offsets, drop, lift) and ranks candidates by their worst Lean row;
   a coordinate refinement follows. An optional filter keeps only reachable
   candidates.

4. **Verify and execute.** The compiled Lean checker prints `ROW <name> <lower>`
   for the family. A certified plan (all rows >= 0) is turned into a waypoint
   sequence for the Panda end effector: grasp, lift, transport, place, retreat.
   Moves use a closed-loop operational-space controller; each move has an IK
   feasibility check and a stall detector, and a failed move ends the attempt.
   The agent then chooses to `resolve` (reuse the family and re-solve),
   `rewrite` (write a new family) or `stop`. As an extension, when only task-goal
   rows are slightly negative while all shared safety rows hold, a plan may run
   as *estimated*.

5. **Evaluate.** The environment's own success check is authoritative.

## Repository layout

```
lean/
  Feasible/Basic.lean         interval arithmetic and the Row type
  Feasible/BowlOnPlate.lean   shared action-family library (grasp, friction,
                              lift, transport clearance, workspace, ...)
  Feasible/Active.lean        the agent-written family (overwritten at runtime;
                              an example family is committed)
  Check.lean                  JSON -> Scene/Plan/Params parser and checker
  lakefile.toml, lean-toolchain
leap/
  beliefs.py                  interval beliefs and multi-view fusion
  checker.py                  driver for the compiled Lean checker
  search.py                   sampling and coordinate refinement
  run_episode.py              plan synthesis and the mask helper
  ik.py                       numerical IK (damped least squares)
  executor.py                 direct waypoint runner used by the demo
perception/
  mock.py                     depth + instance-mask front end with noise
  calib.py                    table-plane depth calibration
harness/
  agent.py                    observe -> think -> compose -> solve -> verify
                              -> execute -> decide loop
  formalizer.py               LLM -> Lean family, compile, retry on errors
  decide.py                   after-attempt decision (resolve/rewrite/stop)
  llm.py                      OpenAI-compatible Chat Completions client
  render.py                   two-view video recorder
  tasks.py                    task table (BDDL, object, target, table height)
  run_task.py                 command-line entry point
tests/                        unit tests (and a skipped integration test)
```

## Requirements

- Python 3.8 with `numpy`, `opencv-python`, `Pillow`, `robosuite==1.4.0`,
  `mujoco==2.3.7` (EGL rendering);
- a local [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) checkout
  (provides the simulator and the BDDL task files; not included here);
- Lean 4 (`leanprover/lean4:v4.19.0`, installed through `elan`) with `lake`;
- an OpenAI-compatible Chat Completions endpoint and key.

## Setup

```bash
# 1. LIBERO-PRO checkout (with its LIBERO dependency) somewhere local
export LIBERO_PRO_ROOT=/path/to/LIBERO-PRO
export PYTHONPATH=$LIBERO_PRO_ROOT:$PWD
export MUJOCO_GL=egl

# 2. Build the Lean checker once
cd lean && lake build check && cd ..

# 3. Model endpoint (no endpoint or key is stored in this repository)
export LEAP_LLM_BASE=https://<your-openai-compatible-endpoint>/v1
export LEAP_LLM_KEY=<your-key>
export LEAP_LLM_MODEL=<model>       # optional
```

`harness/tasks.py` and the demo in `leap/run_episode.py` read
`LIBERO_PRO_ROOT` (default: `scratch/LIBERO-PRO`).

## Running

```bash
python -m harness.run_task \
  --task butter_in_basket \
  --attempts 5 --budget 600 \
  --out-dir harness/out/run
```

`--budget` is a wall-clock limit in seconds, `--attempts` the maximum number
of agent decisions, and `--perception` selects `oracle` or `noisy` mock
perception. `--control joint` switches the arm to joint-position tracking
with the same IK; the default is operational-space control.

Included tasks: `butter_in_basket`, `milk_in_basket`, `ketchup_in_basket`,
`cream_cheese_in_basket`, `cream_cheese_in_bowl`.

Each attempt appends JSON lines to the run log (beliefs, generated plan,
per-move errors, pre-place check, ...) and writes `<out-dir>/<task>.mp4` with
the third-person and wrist views plus the current phase. The agent rewrites
`lean/Feasible/Active.lean` on every family update; the first family is saved
as `Active.default.lean` in the same directory.

## Tests

```bash
pytest tests/ -q
```

The unit tests cover the planner geometry, the Lean checker driver, the
footprint estimator, the orientation math and the pre-place verdict. The
integration test in `tests/integration/` is skipped by default (it needs a
live scene).

## Scope and limitations

- **Perception is mocked.** Depth and instance segmentation are read from the
  simulator and corrupted with controlled noise; the mock stands in for a
  learned depth/segmentation stack (e.g. DA3/SAM3) and is not learned
  perception itself. The simulator and benchmark data are not distributed
  with this repository.
- **Scope.** Only five single-object pick-and-place tasks from LIBERO-PRO are
  included; the scene has one manipulated object and one target container.
- **No learned policy.** The LLM (any OpenAI-compatible endpoint) writes the
  Lean family at runtime; there is no fine-tuning or reinforcement learning.
  Ground-truth object poses are never used for control decisions; the harness
  logs them only for diagnostics.
- **Execution.** There is no collision-aware motion planner: the arm uses a
  closed-loop operational-space controller with an IK feasibility check and a
  stall detector, and the solver's reachability filter is a workspace-distance
  proxy. A small online calibration (`harness/calib.py`) learns a grasp
  landing bias from previous episodes.
- **Results.** Runs in this repository are research experiments with
  randomized initial poses; they are not benchmark numbers and are not
  comparable to the paper's reported results.

## References

This repository implements a minimal version of the idea from:

```bibtex
@article{fan2026leap,
  title   = {LEAP: Lean as Policy for Verifiable Robot Control},
  author  = {Weichen Fan and Kairui Hu and Haiwen Diao and Siyuan Hu and
             Ziyi Wang and Ziqi Huang and Ziwei Liu},
  journal = {arXiv preprint arXiv:2611.36564},
  year    = {2026}
}
```

- Project page: <https://lean-as-policy.github.io/>
- Official code: <https://github.com/WeichenFan/LEAP>

Tasks and simulator come from LIBERO and LIBERO-PRO; please also cite them:

```bibtex
@article{liu2023libero,
  title   = {LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning},
  author  = {Bo Liu and Yifeng Zhu and Chongkai Gao and Yihao Feng and
             Qiang Liu and Yuke Zhu and Peter Stone},
  journal = {arXiv preprint arXiv:2306.03310},
  year    = {2023}
}

@article{zhou2025liberopro,
  title   = {LIBERO-PRO: Towards Robust and Fair Evaluation of
             Vision-Language-Action Models Beyond Memorization},
  author  = {Xueyang Zhou and Yangming Xu and Guiyao Tie and Yongchao Chen and
             Guowen Zhang and Duanfeng Chu and Pan Zhou and Lichao Sun},
  journal = {arXiv preprint arXiv:2510.03827},
  year    = {2025}
}
```

The Lean 4 toolchain and the simulator:

```bibtex
@inproceedings{demoura2021lean4,
  title     = {The Lean 4 Theorem Prover and Programming Language},
  author    = {Leonardo de Moura and Sebastian Ullrich},
  booktitle = {International Conference on Automated Deduction (CADE)},
  year      = {2021}
}

@article{zhu2020robosuite,
  title   = {robosuite: A Modular Simulation Framework and Benchmark for Robot Learning},
  author  = {Yuke Zhu and Josiah Wong and Ajay Mandlekar and Roberto Mart{\'i}n-Mart{\'i}n},
  journal = {arXiv preprint arXiv:2009.12293},
  year    = {2020}
}
```

## License

This repository is released under the MIT License; see [`LICENSE`](LICENSE).
Third-party software and benchmark data used with it (LIBERO, LIBERO-PRO,
robosuite, Lean 4) remain under their own licenses; they are not redistributed
here, except for the small Lean action-family library written for this project.

## Acknowledgements

This project follows the LEAP formulation of action families and verification
by the LEAP authors (Fan et al., 2026); any errors or simplifications are our
own. It evaluates on LIBERO-PRO (Zhou et al., 2025) built on LIBERO (Liu et
al., 2023), uses the robosuite simulation framework, and is written against
Lean 4.
