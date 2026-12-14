# VU1 loops on the GPU: the path and where it stands

Goal: run hot VU1 vertex loops (TimeSplitters' 1C70-1D94 transform loop is the first target) as
GPU vertex shaders, so the VU1 worker stops being one of the two threads that cap heavy 3D views
(docs/PATH_TO_30FPS.md, "TimeSplitters heavy views").

Stages:

1. **Specialized VU1 functions (done, PC):** `src/common/vurec/VuRecSpec.*`. They take Play's
   captured block IR and fold away the VU pipeline bookkeeping for a known control state (the key).
   This gives an exact model of one loop iteration: the base for the GPU analysis and a CPU
   speedup of its own.
2. Iteration model: inputs, outputs and loop-carried values of the continue path; which vertices
   can run independently.
3. Runtime: capture a batch's inputs, skip the loop on the VU, and replace the kick with a GPU draw.
4. GS side: shader generation and batch draws.

## Stage 1 results (TimeSplitters, PC, 3900 frames, `--vurec-verify`, `VUREC_SPEC=1D70`)

- **Exactness:** 0 mismatches against the raw IR (VU state and VU memory) over 1.46-1.57M function
  runs and 3.1-3.5M VU blocks, with and without VuRec's optimizer.
- **Keys:** about 1000 functions, plus about 38k aliases (keys differing only in time words the
  function never reads).
- **IR run per VU block:** 131 for spec functions (optimized) vs 309 for the raw blocks.
- **ARM estimate:** 246 instructions per VU block for spec functions vs 366 for VuRec's per-block
  code. VuRec's regions are not counted, and they help the JIT side, so the real gain is under 33%.
- **Code size:** 7.3 MB of ARM, which is too much for the Vita as it is. Before using this on the
  CPU, it needs fewer keys (or shared code) and hot-path-only compiling.

What made the keys small:

- Play keeps the flag rings' indexes in 0..7, so they are plain key values.
- Every time before pipeTime is one key value ("past"), and every time more than 16 cycles ahead
  is another ("far"). Folds over such a range must give the same result at both ends.
- pipeTime restarts at 0 for every VU program. Leftover ring times from the previous program are
  "far" until pipeTime comes near them.
- A pipeline counter reset to 0 counts as past (pipeTime >= 64 is a guard).
- The cycle quota folds as never running out. Each function records the quota it needs, and Run
  stops when less is left (QUOTADONE stays exact).
- Paths end after 8 VU blocks, or when they come back to a block start they already passed
  (clipper loops).
