# VU1 programs translated ahead of time, for any game (plan, 6 Dec 2026)

Goal: what `tools/vu_aot.py` did by hand for RE4's skinning programs (`Re4Skin`, C++ made at build
time), done automatically on the device for every program any game uploads. Each program is
translated once with whole-program analysis, stored on the memory card next to the JIT cache,
and loaded on later boots. General: nothing in it knows a game.

## Where things stand (measured 6 Dec 2026, Vita, RE4 gameplay, ms per game frame)

| | Re4Skin (default) | `re4_skin=0`: skinning through VuRec |
|---|---|---|
| game fps (steady) | 5.31 | 4.72 |
| skinning programs on the VU1 worker | VU1native 59 | VIFcmd 87 (about 78 for the programs) |
| VU1 worker idle | 55 | 46 |
| GS thread idle | 47 | 17 (`gpu_skin` needs `re4_skin`: vertices go through the GS) |
| emulation thread busy (of the frame) | 180 of 188 | 201 of 212 |

- VuRec, the general VU1 recompiler, is already within about 1.3x of the ahead-of-time C++ path
  on RE4's skinning. The rest of RE4's loss without `Re4Skin` is the GS side: `gpu_skin` (GPU
  skinning) only works with `re4_skin`.
- After today's changes (mixer on core 3, direct exits) the VU1 worker is no longer RE4's limit:
  it is idle 55 ms a frame. The emulation thread is (EE 85, VIF1 feeding about 55, IOP 21).
  **So for RE4 alone this project moves fps little until the emulation thread gets faster.** It
  matters for: retiring the RE4-only paths without losing speed, and VU1-bound games (Silent
  Hill 2: VU1 programs about 300 ms a game frame through VuRec, 2.05 fps).

## What whole-program translation can do that per-block VuRec cannot

VuRec must leave every block in the state Play's JIT would (its contract: flag pipelines,
pipeTime, the FMAC stall slots, Q/P in flight), because any block may be entered from anywhere.
Its own device bench says what that costs on SH2's hottest block: flag computation 31%, clamps
18%, flag ring bookkeeping 17%, the VU math under a quarter.

A program known whole (all code reachable from its entries, up to the E bit) allows:
1. **Program-level flag liveness.** MAC/status/clip results computed only where an instruction of
   the program reads them (FMAND, FSAND, FCAND, ...), or where they leave the program (the last
   values at the E bit). Most programs read no flags: then none are computed.
2. **Static timing.** The pipeline (FMAC stalls, Q/P latency, flag ring slots) simulated at
   translation time along each path; only loop back edges need a fixed point. The run time
   keeps one cycle counter instead of pipeTime and rings.
3. **Exactness at program granularity.** The contract becomes what other units and later programs
   can see: VU1 data memory, the XGKICKs (address, order), VF/VI/ACC/Q/I/P/R and the flags at the
   end, and the cycle count. Internal pipeline state is not observable once the program ends
   (to be checked: Play carries the flag pipelines and pending Q/P across programs; the end
   state is computed exactly, as `Re4Skin` does for its registers).
4. **Proofs or fallback.** Translation goes ahead only when analysis proves its assumptions
   (every Q/P use after its result lands, no VI read-after-write hazard Play models specially,
   no branch in a delay slot, no self-modifying upload during the program, entries known).
   Anything else stays with VuRec or the JIT, block by block, as now.

## Design

- **When:** at MSCAL/MSCNT of an address whose program is not known: hash the reachable code
  (walk from the entry to E bits; branch targets; JR/JALR targets from a table of seen values,
  or fall back). Translate on the VU1 worker the first time (or in the background while VuRec
  runs it), then store under the hash in `ux0:data/VitaPS2/vuaot/<game>.cache`.
- **Front end:** Play's VU decoder through VuRec's capture (`VuRecCapture.cpp`), one IR function
  per program instead of per block, with the CFG of the whole program.
- **Passes:** VuRec's optimizer (`VuRecOpt.cpp`: forwarding, dead stores, CSE, folds) plus the new
  program-level passes: static timing, flag liveness, dead pipeline state, Q/P resolution.
- **Back end:** VuRec's AArch32/NEON back end and A9 scheduler (`VuRecArm.cpp`, `VuRecSched.cpp`),
  with VF in q registers across the whole program and loops kept in registers.
- **Cache:** relocatable like the JIT cache (`JitCache.cpp`), with its own file and fingerprint.
- **Fallback and coexistence:** an untranslatable program runs as today. `g_nativeProgram` (the
  hook `Re4Skin` uses) is the entry point, so the new path replaces it generally.

## Verification

- PC: `--vuaot-verify` runs every program through the JIT and the AOT code (IR interpreter on
  the PC) on copies of the state, and compares the program-level contract (as `--skin-verify`
  does for `Re4Skin`: 68,269 programs, no difference). RE4 and SH2 from boot to gameplay, VuTest.
- Vita: the same with ARM code (`vuaot=2`), then A/B in gameplay.
- Picture checks on the PC (frame hashes) with the feature on and off.

## Stages (estimates)

1. Program discovery, hashing, CFG, the contract and the verify harness on the PC; the IR
   interpreter running whole programs (about 1 week).
2. Static timing and the proofs; flag liveness at program level; RE4 skinning and SH2's programs
   fully covered on the PC with zero differences (1-2 weeks).
3. ARM back end on whole programs, register allocation across loops, the disk cache; Vita verify
   (1-2 weeks).
4. A/B: RE4 with `re4_skin=0` against `Re4Skin` (target: 59 ms or better, so `Re4Skin` can go);
   SH2 against VuRec (target: VU1 programs well under 300 ms a game frame).
5. GS side, separate: a general GPU path for skinned batches, so `gpu_skin` no longer needs
   `re4_skin` (without it RE4 loses about 60 ms of GS time). Its own plan.

## Risks

- Programs that branch on flags or use JR with computed targets get less from it (more fallback).
- The program-level contract must hold for every game: verified per program, and anything
  unproven falls back, so a wrong assumption costs speed, not correctness.
- The Vita's 512 KB L2: whole-program code for many programs at once; measure the footprint.
- For RE4 itself the gain is mostly in generality until the emulation thread gets faster.

## Progress (7 Dec 2026)

Program mode is `VuRecProgram.cpp` (host `--vuaot`, `--vuaot-verify`; Vita `vuaot=1` run, `vuaot=2`
verify against the JIT, off by default).

- PC, RE4 gameplay, 150 frames, `--vuaot-verify --vu-no-loop-variant`: 0 mismatches in 38,897
  program runs, 24.21 ARM instructions per VU cycle (the loop variant is not exact against the
  plain JIT, so it is left out when verifying).
- Vita, ARM code, `vuaot=2`: 0 mismatches (first 276 runs compared, synchronous compile).
- Exits are resolved statically with a value-set lattice (up to 4 constants per field, EQ/NE edges
  narrow). Play's VU JIT keeps nPC unwrapped (above 0x3FFF after JR): members are captured at
  `address & 0x3FFF` but keep the full PC as their constant; that fixed the last mismatches.
- XGKICK and XTOP/XITOP calls are context free: fields stay known across them.
- Context clones (members copied per known VI context) measured: 0.1% fewer instructions for 50%
  more code. Off. Whole-program field promotion (4/4): 24.54, worse. Off.
- Compile time. The Vita ran 3008's first compile more than 750 times slower than the PC (the ARM
  back end never ended in 60 s). Causes: dense blocks x values liveness bit sets (hundreds of MB)
  and `std::set` word sets in dead store analysis. Now per-value liveness and bit sets: PC compile
  15.8 s to 6.3 s for 56 programs, ARM back end 7.0 s to 0.5 s, same code to the byte. Vita: a
  ~180-member program about 2.5-3 s (optimize ~1.9 s, mostly field forwarding and CSE).
- Members are cached across builds (48 of 56 builds are relearns of the same blocks): members
  phase 5.7 s to 0.4 s on the PC.
- Background compile (`vuaot_background`, on for the Vita; host `--vuaot-background`): the VU
  thread captures members, a worker thread stitches, optimizes and makes ARM code; the JIT (or the
  program as it was, for a relearn) runs meanwhile. PC: 0 mismatches.

- Members are made a slice at a time in background mode (2 ms per program start, then 6 ms
  without; `VUAOT_SLICE=ms,gap` on the PC): the VU thread spent 4.5 s on 3008's 181 members in
  one go on the Vita (35 ms on the PC). Slicing showed a bug of the member cache: a hit left a
  capture entry without IR, and a later miss at the same address (another context) used it.
  Fixed. PC, background: 0 mismatches.
- Field forwarding finds overlapping fields by lookup instead of a scan of all known fields
  (same code to the byte; PC optimize 3.4 s to 3.05 s).
- **What the first Vita tries really showed** (av7, av8): the emulation stopped for 35 s to over
  120 s with the EE thread in the JIT (`ps2_JIT` 0.9-1.0). That was the cold EE JIT cache every
  newly pushed eboot starts with, not vuaot: compare runs only on a warm cache (a run without a
  push after the push). On the way the allocator (`FastNew.cpp`) was found full: its fixed 512 KB
  region for 56-byte blocks filled during the boot, and 285,000 small blocks went to newlib's
  malloc (a kernel lock each). FastNew now grows: 256 KB chunks per size class from 4 MB slabs, a
  table of chunks for delete (warm baseline with it: 340 game frames in 90 s, against 346).
- **The crash at about 16-20 s on the Vita** (av13-av15, run and verify alike): the 5-second
  report on the VU thread sorted the program map, which holds a null slot for each entry
  `Find` looked up while its program is still being made. Slicing keeps those slots null for
  seconds. The report skips them.

- **Warm A/B before the disk cache** (av17/av18, 120 s): `vuaot=1` 504 game frames, off 533. The
  worker compiled 3008 ten times (92 s of work on core 3, the SPU2 mixer's core) as it learnt JR
  targets.
- **Disk cache** (in the JIT cache file, category `VAOT`): a program is stored when made and loaded
  at its first start on later boots. Key: the entry, a hash of the 256 bytes there, the options that
  shape the code, and the number of learnt roots (the file keeps a key's first record, so a program
  made again with more roots goes under a new key; loading takes the most roots). The record holds
  the ranges it was made from (checked against VU memory), the roots, then the ARM code; its
  pointers are relocated as the EE recompiler's are. Vita, `vuaot=2`, second boot: 3008 loaded,
  6,113 runs compared, 0 mismatches.
- **JR targets above 0x3FFF are learnt now**: 3008 stopped 208 times at 0x55C0 (Play's VU JIT
  leaves a JR's target unwrapped) and the root was refused, so it was made again and again. Roots
  keep the full PC up to 0x10000, as the JR exits compare it. PC, 300 frames: 232,135 runs
  compared, 0 mismatches; 3008 stops 0 times (208 before).

- **A/B on warm JIT and program caches** (Vita, RE4 gameplay, 120 s, `vuaot_rebuilds=0` so no
  compiles; the cache filled by a run before):

  | | game frames | VU1 worker, ms a game frame |
  |---|---|---|
  | `Re4Skin` on, vuaot (only 3008 is its) | 530 | |
  | `Re4Skin` on, off | 537 | |
  | `re4_skin=0`, vuaot (av28) | 479 | programs 75 (VU1native), kicks 12, VIF commands 8, idle 43 |
  | `re4_skin=0`, VuRec blocks (av29) | 473 | programs and VIF commands 77 (about 69 + 8), kicks 9, idle 49 |

  **Whole programs as made now are no faster than VuRec's blocks on the Vita** (75 against about
  69 ms for the skinning programs; fps the same within noise). The PC count (24.2 ARM
  instructions a VU cycle) was not a gain over the blocks either. What the plan's gain needs and
  is not there yet: flag work dropped at program level where no instruction reads the flags
  (`ARM per VU cycle by IR op`: stfield 4.2, ldfield 2.2, and 2.0, clamps 1.7, MAC/clip flags
  2.3 of 24), the pipeline (`pipeFmacWrite`, `pipeTime`) simulated at translation time instead
  of stored, and the kicks (12 against 9 ms: XGKICK as a port call).

- **Timing fields alone promoted** (pipeFmacWrite and pipeTime, `VUREC_PROMOTE_LO=1744
  VUREC_PROMOTE_HI=1796 --vuaot-promote 0 0`): 24.23 ARM instructions a VU cycle against 24.21,
  0 mismatches. Field stores fall (4.20 -> 4.06) but phi moves come back (jmp 0.28). Static timing
  needs more than promotion: a pass that proves two values at a join differ by a constant on every
  incoming edge (pipeline write time minus pipeTime), so the stall compares and selects fold.

- **Known pending write masks (`vuaot_known_masks`, host `--vuaot-no-known-masks` to turn off;
  on):** the stall checks read `pipeFmacWrite` a 32-bit lane at a time, while the blocks store it
  as 128-bit constants, so promotion skipped it and forwarding missed it (program 1408: 290 lane
  loads, 855 vector stores left). The stitched program's known-field pass
  (`PropagateKnownFields`, in `KnownProgramFields`) now also follows the 12 lanes, and with
  `useSets`:
  - values as sets of up to 8 constants (a load of a field that is one of a few, and arithmetic
    and selects of them);
  - a branch whose answer is the same for every value its operands can be becomes a jump, and the
    other way is not followed (an optimistic fixed point, so loops keep what they can);
  - a store of what the field is known to hold already is removed;
  - a flag-ring write (`pipeMac`/`pipeSticky`/`pipeClip`, index & 7) forgets only the ring's
    bytes, not every field above it (that was what left most lanes unknown).

  The proof the earlier note asked for (pipeline write time minus pipeTime constant on every
  incoming edge) turned out to be this: the slots hold masks by relative time, so equal constants
  on every edge are enough. PC, RE4 gameplay, 150 frames, default program setup: **24.21 -> 22.94
  ARM instructions per VU cycle** (-5.3%), 0 mismatches in 38,897 runs; program 1408 123,904 ->
  114,144 ARM bytes. With the timing fields also promoted: 22.82. Vita, `re4_skin=0`, `vuaot=2`
  on warm caches: 146,188 runs compared, 0 mismatches. Vita A/B (`vuaot=1`, 120 s, three clean
  pairs): game frames 466/472/468 against 463/470/465, VU1 thread busy 80.8/78.5/75.9% against
  82.7/81.2/78.9%. Small but the same way each time; the field stores (stfield 3.5 of 22.8) and
  flag work are still the biggest costs.

- **MAC flag work moved to the exits that need it (`vuaot_mac_sink`, on; host
  `--vuaot-no-mac-sink`).** A block's last MAC results stay queued when `MacFlagsReadAfter` finds
  a reader on some way after it, so a loop body whose exit leads to a reader queued them on every
  pass. Now each member clone, once its exits' targets are known, moves its tail queue work (the
  pipeMac ring and index stores after which nothing in the member reads pipeMac, with the values
  only they use: `md.makesz`, index arithmetic, the index load) to just before the exits whose
  next code may read the flags (`MacFlagsReadFrom`: the same walk from the target; returns and
  unknown JR targets count as readers). The other exits do none of it. Found from the IR (no Play
  change); members with a loop, or with moved work not on every way to an exit after it, stay as
  they are. RE4, 150 frames: 3,046 stores moved, 608 exits without the work and 1,216 with it.
  Skinning loop body (program 1408, member 12B8) 631 -> 563 ARM instructions per run.
  Also an exact optimizer peephole: a clamp of a value every lane of which is already finite or
  kept by the clamp (int conversions, clamps, sign and lane moves of them) is the value (3 clamps
  in that loop body). PC, default program setup: **22.94 -> 20.87 ARM instructions per VU cycle**
  (-9.0%; the sink alone 21.06), 0 mismatches in 38,897 runs; 600 frames: 615,986 runs, 0
  mismatches, 20.96. PC screenshots with the sink vary run to run, but so do three runs without it
  (the same frames, the same alternatives), so they say nothing here; the verify is the check.
  Vita (`re4_skin=0`, built before the clamp peephole): `vuaot=2` on warm caches 145,200 runs
  compared, 0 mismatches. A/B (`vuaot=1`, 120 s, three pairs): game frames 472/465/468 without
  against 470/460/483 with, VU1 thread busy 66.5/65.8/66.4% against 64.9/66.4/62.8%: no clear
  change. The emulation thread is about 94% busy in every run and is the limit; about 50 ms/s of
  it is still waiting on the VU1 worker (VIFlock).

- **Flag ring scans across blocks (`vuaot_flag_scan`, off until a Vita A/B; host
  `--vuaot-flag-scan`).** A flag read checks all 8 slots of its ring (time <= pipeTime +
  relative; the newest ready slot wins). `FoldFlagScans` follows, through the stitched program,
  each slot's time minus pipeTime as a range, by distance below the ring's index. SSA loads of
  pipeTime and of the index are "tokens" with how far the field has moved since, so queue work in
  one member (stores of pipeTime + c at index + k) and a scan in the next relate. Joins keep the
  hull of the ranges; ranges past +-256 become unbounded. A time compare whose answer is the same
  for the whole range becomes a constant; the optimizer folds the selects and drops the loads.
  Exact while pipeTime stays below 2^31 - 512 in a run: RunProgram checks it is below 2^30 at the
  entry (BeginProgramContext sets 0). Member 13B0's MAC scan (115 ARM, 6.9% of program 1408)
  becomes one slot load (values[(index + 4) & 7]); the clip scans of members 1418-1460 go from 92
  to 20 ARM. PC, default program setup, 150 frames: **20.87 -> 19.77 ARM instructions per VU
  cycle** (-5.3%), 5,880 compares decided, 0 mismatches in 38,897 runs; 600 frames: 20.96 ->
  19.59, 0 mismatches in 615,986 runs. Not measured on the Vita yet (offline).

- **Stores sunk through jumps onto the quota exits (off: Vita `vuaot_sink_jumps`, host
  `--vuaot-sink-jumps`).** SinkStores moves stores that are dead on a branch's hot way onto its
  exit path, but only from the block ending in that branch. In a stitched program the quota check
  is a block of its own (`ldfield [8]; condjmp -> exit`) and the stores (cycleQuota, pipeTime, the
  registers) are in the block that jumps to it. With `g_sinkThroughJumps` (set only around the
  program's Optimize) the scan carries on backwards through blocks that end in a jump into the
  next one scanned and are its only way in (up to 8). PC, default program setup with the flag
  scan, 150 frames: **19.77 -> 19.34 ARM instructions per VU cycle** (-2.2%), 0 mismatches in
  38,897 runs; st cycleQuota 0.16 -> 0.09, st pipeTime 0.12 -> 0.08. 600 frames: 19.59 ->
  19.16 with the flag scan, 20.96 -> 20.33 without it (-3.0%), 0 mismatches in 615,986 runs each.
- **Vita, 8 Dec 2026, at 500 MHz (PSVshell profile), `re4_skin=0`, flag scan and sink jumps
  together:** `vuaot=2` on two boots 161,114 and 167,998 runs compared, 0 mismatches. A/B
  (`vuaot=1`, 120 s, three pairs, off first): game frames 499/452/429 off, 487/427/426 on; VU1
  thread busy 53.2/58.3/62.0% against 49.6/58.8/57.2%. No gain (the emulation thread is the
  limit); both stay off.
- Tried and dropped: copying the delay slot chain after a join for the way that stored a
  known branch target, so the reload of nDelayedJumpAddr and its branch fold. Every chain that
  passed the other checks (2,551 in 150 frames of builds) defines values used after it, so a copy needs phis at
  every merge, in the hot program with vector values (phi moves through the stack), for at most
  the load (0.08 ARM per VU cycle) and a branch.
- Not dead: the pipeFmacWrite "clear writes" (a zero vector per instruction slot). The block's
  end writes only the nonzero mask lanes, so the clears are what zero the rest.

Next: the remaining field stores (stfield) and the kicks.
