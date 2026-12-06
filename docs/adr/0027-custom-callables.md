# ADR 0027: Custom callables with the compiled core

- Status: Accepted (2026-12-05)
- Date: 2026-12-05
- Deciders: the maintainer (abj360)

## Context

Phase 4 moves the engine (lane E) and forms and matching (lane F) into the Rust core. Several
public names take a Python function from the caller, and the work around those functions moves
to Rust. ADR 0025 (decision 13) made this record a gate: lane E, and tasks F2 and F3, wait until
it is accepted. The transition plan's D13 recommended "evaluate once in Python, pass data".

Inventory, from `git grep 'Callable\['` and the `Protocol` classes under `e8s/` at `e8044743`:

| Callable                       | Public names that take it                                                                            | Called by                               | How often                                                                                                                      | Input, output                                                          | Lane         |
| ------------------------------ | ---------------------------------------------------------------------------------------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------- | ------------ |
| `MotionFn`                     | `MotionRegistry`, `register_motion`, `PathEngine(motions=)`, `custom_path(registry=)`                | `compile_plan`, through `_custom_curve` | Once per `custom` path row each time its transition compiles: once per engine with the cache on, every call with `cache=False` | `u` of 513 shares, start, end, params JSON; returns (513, 2) positions | E1           |
| `MotionFn`, registration probe | `register_motion`                                                                                    | `register_motion`                       | Once per registration                                                                                                          | 9 shares on a fixed probe move                                         | stays Python |
| `FormFn`                       | `FormFnRegistry`, `register_form_fn`, and `registry=` on `layout`, `placements`, `place`, `rebuild`… | `form_layout._generated_points`         | Once per layout of a `generated` form                                                                                          | params JSON, `n`; returns (n, 2) slots                                 | F3           |
| `FormFn`, registration probe   | `register_form_fn`                                                                                   | `form_fns._probe`                       | Once per registration                                                                                                          | `fn({}, 4)`                                                            | stays Python |
| `CostFn`                       | `MatchOptions.cost_fn`, through `match`, `cost_matrix`, `place(match_options=)`                      | `match_cost._cost_fn_matrix`            | Once per (spot, slot) pair per cost build, spots then slots: 250,000 calls at 500 by 500                                       | spot ID, slot index, start, target; returns one cost                   | F2           |
| `where` predicate              | `where(set_, predicate)`                                                                             | `where`                                 | Once per placement of the set                                                                                                  | a pydantic `Placement`; returns a bool                                 | K, not E/F   |
| `Rename`                       | `e8s.cast.rewrite.rewrite_spots`, `rewrite_spot_ids` (module names, not top-level)                   | `rewrite`                               | Once per spot ID                                                                                                               | a spot ID; returns the new ID or None                                  | stays (P1)   |

Every other `Callable` under `e8s/` is a private helper (`engine_facing.position_of`,
`paths._edit`, `geo.affine`) or belongs to `e8s/show/`, which lanes E and F do not edit.

Facts that shape the decision:

1. **v0.4.0 already turns a motion into data.** `_custom_curve` calls the motion once with 513
   shares (`CUSTOM_SAMPLES = 257` plus the 256 midpoints), checks the shape, the finite values,
   the ends and the midpoint resolution, and keeps the 257 samples as a `Polyline`. Every
   position, segment, facing and gap of that row comes from the polyline, never from the
   function. Form generators work the same way: one call returns the slots.
2. **The built-ins are a vocabulary already.** Four motions (`weave`, `zigzag`, `figure_eight`,
   `spiral`) with typed parameter models, and three generators (`rose`, `sine_wave`, `spiral`).
   The four motion names are reserved: a `MotionRegistry` refuses to bind them to another
   function (`RESERVED_MOTION`). Generator names are not reserved: `FormFnRegistry(fns=...)` can
   bind `rose` to any function.
3. **Purity is a contract, not a check.** `MotionFn` documents a pure function; nothing verifies
   it. Exceptions differ by kind today: `cost_fn` failures become `MatchError` with a hint and
   the original as `__cause__`; registration probes become `PathError` or `SchemaError`; an
   exception raised by a motion at compile or a generator at layout escapes as raised.
4. **Only Python callers can supply one.** The wasm build has no Python. Registries are not
   stored (`FormFnRegistry` and `MatchOptions` with a `cost_fn` refuse JSON). A stored show keeps
   the motion's name and parameters only. `validate_show` and `compile_issues` in `e8s/show/`
   compile with `DEFAULT_MOTIONS`, so a show that uses a user motion reports `UNKNOWN_REF` there
   today; the same is true of the ten analysis helpers that ledger IDs UP-9.2-31 and UP-9.2-32
   cover.
5. **Phase 4 rules.** No behaviour change except ledger defects, the v0.4.0 tests are the oracle,
   no new stored shape, no new error code but `CORE_PANIC`, `e8s-core` has no Python dependency,
   and public signatures stay (plan, "Global Constraints").

## Decision

Option B: **user callables run once per compile, layout or cost build, from the binding, and
the core consumes only their output.** Built-in motions and generators run natively in the core.
The maintainer accepted it on 2026-12-05 and answered the five open questions of the proposal;
decisions 5, 8, 11, 12 and 13 record the answers.

1. **The core never holds a Python object.** `e8s-core` takes data: a (513, 2) sample array per
   user-motion row, an (n, 2) slot array per user-generated form, an (n, m) extra-cost matrix.
   `e8s-py` calls the user's function, checks nothing itself, and passes a read-only borrow of
   the returned array to the core, which runs the v0.4.0 checks with the v0.4.0 codes, messages,
   hints and context. The same core entry points serve wasm, where only built-ins exist in
   Phase 4.
2. **Built-ins are native, chosen by identity.** The binding runs a motion or generator in the
   core when the registry maps the row's name to the library's own function object
   (`registry.get("weave") is weave`), and calls Python otherwise. The check is by identity,
   not by name, because generator names are not reserved. The public functions `weave`, `zigzag`,
   `figure_eight`, `spiral_motion`, `rose_points`, `sine_wave_points` and `spiral_points` keep
   their signatures; their bodies call the core.
3. **Same calls, same order, same count as v0.4.0.**
   - A user motion is called when its transition compiles, with the same 513 shares, start, end
     and params (the row's `motion_params` as plain JSON), once per row per engine with the cache
     on and on every compile with `cache=False`. Never during `positions`, `sample`, `frames`,
     `segments` or `min_gaps`.
   - A user generator is called once per layout with `(params, n)`.
   - A per-pair `cost_fn` is called once per (spot, slot) pair, spots in problem order, slots
     in index order, from a Rust loop in the binding. The negative-or-NaN check runs after the
     last call, as today.
4. **Caching.** A plan whose rows use only built-ins is cached beside its `TransitionSpec`
   (ADR 0025 decision 6). A plan with a user-motion row is cached in the `PathEngine` that
   compiled it, because it depends on the registry as well as the part.
5. **Errors (maintainer's answer 1).** An `Exception` raised by a user callable becomes the
   area's `E8sError`, with the original as `__cause__` and a hint: `MatchError` for `cost_fn`
   (unchanged), `PathError` (`PATH`) for a motion, `SchemaError` (`SCHEMA`) for a generator.
   Each hint states the function's contract, as the registration probes do. `BaseException`
   subclasses that are not `Exception` (`KeyboardInterrupt`, `SystemExit`) pass through
   unchanged. The binding holds no borrow of the part cache or of any core value across a
   Python call, so a callable that calls `e8s` again is safe. Every binding entry runs under
   `guard`, so a panic is `CORE_PANIC`.
6. **The GIL.** The binding is attached while it calls Python and builds the inputs. The core
   work that follows may detach. No core loop reattaches to call Python.
7. **Determinism.** The core's guarantees (byte-identical results across the CI cells, hash
   seeds and native against wasm) cover built-ins fully and user callables given the same
   output. A user function that is not pure, or whose own numpy result differs between
   platforms, moves its own rows only. The library does not call a function twice to check it.
8. **Unknown names in wasm or without the registry (answer 3).** A row naming a motion the
   registry does not hold raises `UnknownRefError` (`UNKNOWN_REF`) with the registered names in
   the hint, in every build, as v0.4.0 does. D13's baked samples in the show file and the
   `CUSTOM_UNAVAILABLE` code move to Phase 5. Until then a browser app reports `UNKNOWN_REF`
   for a user motion.
9. **`where` and `Rename` stay Python.** A predicate over a pydantic `Placement` has no core
   counterpart until Phase 6 moves the models. Lane K keeps `where` in `e8s/cast/select.py`,
   its one definition beside the re-exports. `rewrite.py` stays (P1).
10. **`motions=` on the analysis helpers.** The ten helpers that UP-9.2-31 and UP-9.2-32 cover
    take a keyword-only `motions: MotionRegistry = DEFAULT_MOTIONS` and pass it to every
    engine they build (task E3).
11. **A batch form of `cost_fn` (answer 4).** `cost_fn` keeps its per-pair form and gains a
    batch form, so a `match` at 10,000 spots can meet its budget with a cost function:
    - `MatchOptions` gains `cost_form: Literal["pair", "batch"] = "pair"`, excluded from JSON
      like `cost_fn`; `"batch"` without a `cost_fn` raises `SchemaError`. The form is declared,
      never guessed from the function's signature.
    - Batch signature, `BatchCostFn` in `e8s/choreo/match_models.py` beside `CostFn`:
      `cost_fn(entities, starts, targets) -> (n, m)`, with `entities` the spot IDs in problem
      order, `starts` (n, 2) and `targets` (m, 2) read-only arrays, and column j for slot j.
      It is called once per cost build, by the binding.
    - Its result goes through the per-pair rules: an exception, a non-numeric result or a shape
      other than (n, m) raises `MatchError` ("cost_fn failed"), chained; a negative or NaN
      cost raises `SchemaError`; infinity forbids the pair. Every `cost_fn` hint names both
      forms.
    - The six `test_match.py` tests that pin the per-pair-only behaviour are rewritten in F2,
      each run over both forms, and listed in its commit body as recorded intended changes:
      `test_cost_fn_adds_cost_and_infinity_forbids`, `test_cost_fn_rejects_negative_costs`,
      `test_crossing_weight_untangles_a_cheaper_crossing`,
      `test_regression_match_wraps_a_failing_cost_fn`,
      `test_regression_match_cost_fn_error_is_chained_and_teaches` and
      `test_regression_match_wraps_a_non_numeric_cost_fn_result`.
12. **`motions=` in `e8s/show/` (answer 2).** `validate_show`, `compile_issues` and
    `revalidate` take the same `motions=` keyword and compile with it. Lane P, which owns
    `e8s/show/`, makes the change after P2; lanes E and F do not edit `e8s/show/`.
13. **The API snapshot (answer 5).** The `motions=` change refreshes the API snapshot in E3,
    with the ten names backticked in the commit subject. This is an approved exception to the
    plan's rule that the API snapshot changes only in X2. F2's `cost_form` and lane P's
    `motions=` follow the same rule: the commit that changes a public name names it.
14. **What changes for each public name.**

    | Public name                                                                                                  | Phase 4 change                                                                                                                                                                 | Task |
    | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---- |
    | `MotionFn`, `MotionRegistry`, `register_motion`, `motions`, `MotionInfo`, `custom_path`                      | None. `motion.py` stays Python                                                                                                                                                 | E1   |
    | `weave`, `zigzag`, `figure_eight`, `spiral_motion`                                                           | Same signatures; bodies call the core                                                                                                                                          | E1   |
    | `PathEngine`                                                                                                 | Same signature; user motions called by the binding at compile; caching as decision 4; a raising user motion now raises `PathError`                                             | E1   |
    | `min_gaps`, `suggest_delays`, `suggest_waypoint`                                                             | New keyword-only `motions: MotionRegistry = DEFAULT_MOTIONS`, passed to every engine they build; flips UP-9.2-31 (3 cases)                                                     | E3   |
    | `speed`, `speeds`, `motion_contrast`, `position_at`, `direction_of_travel`, `energy_curve`, `phrase_profile` | The same keyword; flips UP-9.2-32 (7 cases)                                                                                                                                    | E3   |
    | `FormFnRegistry`, `register_form_fn`, `form_fns`, `FormFnInfo`, `GeneratedRecipe`                            | None. `form_fns.py` stays Python                                                                                                                                               | F3   |
    | `rose_points`, `sine_wave_points`, `spiral_points`                                                           | Same signatures; bodies call the core                                                                                                                                          | F3   |
    | `layout`, `placements`, `place`, `rebuild` and the form edits that take `registry=`                          | Same signatures; a user generator is called by the binding once per layout; a raising generator now raises `SchemaError`                                                       | F3   |
    | `MatchOptions` (`cost_fn`), `match`, `cost_matrix`                                                           | Per-pair `cost_fn(entity, slot, start, target) -> float` unchanged, called from the binding's Rust loop; new `cost_form` and batch form (decision 11); `to_json` still refuses | F2   |
    | `where`                                                                                                      | None; not ported                                                                                                                                                               | K    |
    | `validate_show`, `compile_issues`, `revalidate`                                                              | New keyword-only `motions: MotionRegistry = DEFAULT_MOTIONS` (decision 12)                                                                                                     | P    |

    The `motions=` keyword is additive. The wrapped exceptions each get a `test_regression_`
    test: `test_regression_failing_user_motion_raises_path_error` (E1) and
    `test_regression_failing_form_generator_raises_schema_error` (F3).

## Alternatives

- **A. Call back into Python from the core per evaluation.** Rejected. v0.4.0 positions come from
  the 257-sample polyline, so evaluating the function at each query changes positions, segments
  and gaps, and the parity gate fails by design. A callback costs 143 ns per point from Rust:
  300 user-motion spots cap `sample` at about 23,000 frames/s from the callbacks alone, with the
  GIL held through the whole loop. `segments` and `min_gaps` lose the polyline that bounds
  their error. `e8s-core` would need a callback trait threaded through the engine, and the wasm
  build has no Python to call.
- **B-Python. Evaluate in the Python modules that stay, then pass arrays.** Rejected for
  `cost_fn`: today's Python loop costs 539 ns per pair (139 ms at 500 by 500, 69% of the
  0.2 s `match` budget) against 116 ns from a Rust loop (29 ms). For motions and generators the
  two are equal (18.9 against 18.7 µs per weave row), so one rule for all three keeps the
  binding the only caller.
- **C. A declarative vocabulary only.** Rejected as a replacement: without an escape hatch it is
  option D for user code, and new motion or cost kinds are new capability, which is Phase 5.
  Kept in part: the existing built-ins are the vocabulary, native in the core.
- **D. Drop custom callables.** Rejected. There are no users, so a removal needs no shim, but
  the cost of keeping them is one call site per kind in the binding, while removal deletes at
  least `MotionFn`, `register_motion`, `MotionRegistry.with_motion`, `register_form_fn`,
  `FormFnRegistry` and `MatchOptions.cost_fn`, rewrites 37 call sites in 9 v0.4.0 test files
  (the ledger tests of UP-9.2-31 and UP-9.2-32 among them), and breaks the Phase 4 exit rule
  that the API snapshot differs only by names whose removal was due. The project's own
  instructions name `MotionFn` and `register_form_fn` as the extension points.
- **A batch form only, replacing the per-pair form.** Rejected by the maintainer's answer 4:
  the per-pair form stays the simple choice for small shows, and the batch form sits beside it.
- **Tell the two forms apart by the function's signature.** Rejected: `inspect.signature` fails
  on many callables (builtins, `functools.partial` of C functions) and guesses wrong on
  `*args`; a declared `cost_form` cannot.
- **Bake user-motion samples into the stored show in Phase 4 (D13), with a
  `CUSTOM_UNAVAILABLE` code.** Rejected for Phase 4: a new stored shape and a new error code,
  both outside the phase. The maintainer moved both to Phase 5 (answer 3).
- **Check purity by calling each user function twice.** Rejected: it doubles the cost and adds
  a refusal that v0.4.0 does not have.

## Consequences

- Lane E and tasks F2 and F3 can start once this is accepted. `e8s-core` stays free of PyO3 and
  builds for wasm unchanged.
- `compile_all` stays far inside its budget even when every row is a user motion: about 0.38 s
  for 18,900 rows of a 300 by 64 show, at 20 µs per row, against 2 s. Today's Python spends
  224 µs per such row, so the port is about ten times faster on them.
- `match` at 500 by 500 with a trivial `cost_fn` drops from 139 ms of cost building to about
  29 ms; without one, nothing changes.
- Behaviour changes in Phase 4 beyond the ledger flips, all approved on 2026-12-05: a user
  motion or generator that raises now raises `PathError` or `SchemaError`, chained to the
  original (no v0.4.0 test pins the old raw exception); `cost_fn` has a batch form, and six
  v0.4.0 tests are rewritten for it; `motions=` reaches ten analysis helpers and, through
  lane P, three validation functions.
- The API snapshot changes in E3, F2 and lane P as well as X2.
- Until lane P lands decision 12, `validate_show`, `compile_issues` and `revalidate` compile
  with the default motions, so a show with a user motion reports `UNKNOWN_REF` there.
- Until Phase 5, a browser app sees `UNKNOWN_REF` for a show that names a user motion. The
  core's entry points already take samples, so Phase 5 only has to store and read them.
- A batch `cost_fn` returns an (n, m) float64 matrix: 800 MB at 10,000 by 10,000, the size of
  the dense cost matrix the solver already holds at that size.
- `MotionRegistry` and `FormFnRegistry` stay Python objects until Phase 6; the core never sees
  them.

## Numbers

Measured on 2026-12-05: Apple M4, macOS 26.6, Python 3.14.8, rustc 1.100.0, PyO3 0.30.1 with
`abi3-py313`, the `numpy` crate 0.30.0, release profile with thin LTO, base `e8044743`. The
binding figures come from a throwaway extension built outside the repository; each is the best
of 7 runs (cost building, 3).

| Measure                                                                | Value                                           |
| ---------------------------------------------------------------------- | ----------------------------------------------- |
| Empty Python call from Rust, attached                                  | 12.9 ns                                         |
| Empty Python call from Rust, detach and reattach around each call      | 43.1 ns                                         |
| `cost_fn`-shaped call from Rust (`str`, `int`, two tuples, float back) | 115.6 ns per pair, trivial lambda body included |
| v0.5 `build_costs`, 500 by 500, without and with that `cost_fn`        | 4.2 ms; 138.9 ms (539 ns per pair)              |
| The same extra cost as one numpy matrix                                | 0.24 ms                                         |
| `weave`, 513 samples, Python called from Python                        | 18.9 µs per row                                 |
| `weave`, 513 samples, Python called from Rust, (513, 2) array back     | 18.7 µs per row                                 |
| A weave evaluated natively in Rust, 513 samples                        | 2.25 µs per row                                 |
| Per-point motion callback from Rust (option A)                         | 143.1 ns per point                              |
| v0.5 compile of a `weave` row against a straight row, 900 rows         | 224.3 µs; 17.8 µs                               |
| Option A, 300 user-motion spots, callbacks per frame                   | 43 µs, a ceiling of about 23,000 frames/s       |
| Option B, `compile_all` with 18,900 user-motion rows, estimated        | about 0.38 s; budget 2 s                        |
| Option B, `match` 500 by 500 with `cost_fn`, cost building, estimated  | about 29 ms; budget 0.2 s for the whole `match` |
| Per-pair `cost_fn` at `MAX_SPOTS` 5,000 by 5,000, from Rust, estimated | about 2.9 s                                     |
| Per-pair `cost_fn` at 10,000 by 10,000, from Rust, estimated           | about 11.6 s                                    |
| Batch `cost_fn` as one numpy matrix at 10,000 by 10,000, estimated     | about 0.1 s (0.24 ms times 400) and 800 MB      |

The compile rows use `seeded_show(11, 300, 4)` with every row set to `weave` (`cycles` 2,
`amplitude` 0.5). The native weave uses Rust's `sin`, not `libm`; it is an estimate of order,
not a parity result.

## What would change our mind

- A batch `cost_fn` that still misses the 10,000-spot `match` budget, in time or in memory:
  then the cost moves to a declarative term the core evaluates per pair, a Phase 5 capability.
- Baked samples that make show files too large: each user-motion row stores 257 vertices,
  about 4 KB as float64, so 18,900 such rows add about 78 MB. Then Phase 5 prefers samples
  that the app supplies through the same entry points.
- A user-motion row that compiles slower than 50 µs in the core on the CI runner class: then
  the binding's call path is profiled before lane E closes.
- A need for user callables at query time, such as a motion that depends on the playhead:
  that is a new capability for Phase 5, decided on its own.

## References

- ADR 0025 (core architecture), decisions 5, 6, 9 and 13; ADR 0026 (public model interface).
- Transition plan, decision D13 and section 4.3, in the maintainer's agent notes.
- Plan: `docs/superpowers/plans/2026-11-24-phase-4-engine-port.md`, "Global Constraints", P1,
  P2, tasks E1, E3, F2 and F3.
- Phase 4 ledger map (UP-9.2-31, UP-9.2-32), in the maintainer's agent notes.
- Code: `e8s/choreo/motion.py`, `engine_compile.py` (`_custom_curve`, `CUSTOM_SAMPLES`),
  `engine.py`, `form_fns.py`, `form_layout.py` (`_generated_points`), `match_cost.py`
  (`_cost_fn_matrix`), `match_models.py`, `avoid.py`, `motion_stats.py`, `e8s/cast/select.py`
  (`where`), `e8s/cast/rewrite.py`, `e8s/show/validate.py` (`compile_issues`).
- Tests: `tests/unit/choreo/test_engine_compile.py`, `test_motion.py`, `test_form_fns.py`,
  `test_match.py`, `test_avoid.py`, `test_motion_stats.py`.
