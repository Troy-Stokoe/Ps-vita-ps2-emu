# EeRec: a new EE recompiler (plan, 30 Nov 2026)

Goal set by the user on 30 Nov 2026: cut RE4's frame time in half (5.17 to ~10.4 game fps). Each of the
three threads has to get to ~96 ms a game frame. This file covers the emulation thread's largest
item, EE code; the other threads are listed at the end.

## Where RE4's time goes (Vita, prof26: 91d41c6 defaults, ms a game frame, 5.17 fps)

| Thread | Busy | Largest items |
|---|---|---|
| Emulation | 182 | EE code 88, VIFcopy 22, IOP ~22 (IOP 11, kernel 7, I/O 4), relay direct/world 15, VIFqueue 11, VU1quiet 8, EEioDma 5 |
| VU1 worker | 169 (idle 24) | RE4 native skinning 73, RE4 world HLE 43, VIF unpack 19, VIF DIRECT 17, VIF commands 10 |
| GS thread | 146 (idle 44) | ~25 items: feedWrite 16, worldRet 14, registers 11, world draws 11, download 9, skinLoop 8 |

CPU per thread: emulation 98%, GS/UI 77-86%, VU1 56-79%, SPU2 audio 16-19%. No thread has room
to take work from another: the per-frame work itself has to halve.

**VuRec instead of RE4's native VU1 code (NS1/NH1, 30 Nov):** skinning natively 73 ms, in VuRec
123 ms (4.04 fps against 5.17); both native paths off: 1.86 fps. The native paths stay.

## Why the EE JIT is slow (tools/jit_arm_report.py, prof26)

20.2 ARM instructions per EE instruction over RE4's hot blocks. Seen in the code:
- every guest register write goes to the context, its upper 32 bits too (`str 0` to the high word);
- addresses that are constants (scratchpad 0x70000000...) still get the run-time page check;
- VU0 macro code: every VF operand loaded from and stored to the context, operand clamps per
  operand, the 8-slot MAC/sticky flag pipeline kept up to date per FMAC (~40 ARM instructions);
- one basic block at a time: nothing stays in registers across blocks.

## The plan: the VuRec pipeline for EE code

VuRec already takes Jitter IR (Play's front end, the reference semantics) through SSA, an
optimizer (forwarding of context fields across blocks, dead stores, CSE, folds) and an
AArch32/NEON back end. EeRec reuses it for EE blocks:

1. **Capture** (done): `CEeBasicBlock::CompileRange` into a capture-only jitter;
   `VuRec::ConvertCaptured` converts any front end's statements. `tools/eerec_dump.cpp`,
   `tools/eerec_report.py` report coverage over a run's hot blocks.
2. **IR for the EE**: guest loads and stores (GUESTLOAD/GUESTSTORE: RAM fast path, page table,
   handler call) as IR operations the optimizer understands (constant addresses resolved at compile
   time: RAM or scratchpad direct, hardware registers straight to the handler); 64-bit operations
   split into 32-bit halves (ADD64/SUB64 with carry, CMP64, shifts, AND64), so dead upper halves
   disappear; EE exits (EXTERNJMP links, quota, exception poison).
3. **Regions**: hot chains and loops of EE blocks compiled together, guest registers in host
   registers across them, VU0 macro VF registers in NEON registers, VU0 flags only where read.
4. **Verification**: like VuRec (`vurec=2`): each region run against the JIT from the same state,
   every guest-visible field compared; PC first (interpreter back end), then the Vita.
5. **A/B on the Vita**, RE4 and SH2.

### Coverage of RE4's hot EE code today (prof26, 300 hottest buckets, weighted)

First statement the converter does not take, share of EE samples: GUESTLOAD 58%, ADD64 12%,
GUESTSTORE 10%, CMP64 6%, SLL64 3%, AND64 2%, a few MD pack/unpack and multiply operations.

## Status (30 Nov 2026, evening)

- **Converter**: 98.7% of RE4's hot EE samples (300 hottest buckets) convert. 64-bit values are
  pairs of 32-bit halves (ADD64/SUB64 with carry, CMP64, constant and variable 64-bit shifts with
  no shift by 32 anywhere, MERGETO64/EXTLOW64/EXTHIGH64, 32x32->64 MUL/MULS), guest memory is
  `GuestLoad`/`GuestStore` (operand b: the fast RAM base, a `LoadPtrField` the optimizer shares),
  MMI word unpacks. Left: helper calls taking a 64-bit argument (1.3%), DIV/DIVU (op 17/18).
- **Memory handler model**: a handler (unmapped page) may change system fields (COP0, the
  exception flag, the cycle quota) but never guest data (GPR, HI/LO, SA, FPU, COP2): the optimizer
  keeps guest registers forwarded across memory accesses and forgets/keeps stores of system
  fields only (`VuRec::IsGuestDataField`).
- **Verified on the PC** (`vitaps2_host --eerec-verify [--eerec-opt]`, RE4 gameplay from
  state_b2, 200 frames): every EE block execution runs in the IR interpreter first with its stores
  kept aside, then the JIT; every MIPSSTATE word and every stored byte compared.
  **25.9M block executions, 0 mismatches**, captured and optimized IR both (the optimizer takes
  the IR from 1.085M to 0.756M instructions). Not compared: executions reaching a memory handler
  (0.4%), blocks with helper calls (0.1%).
- **ARM back end** (VuRec's): guest accesses as the JIT makes them (RAM inline, page lookup and
  handler out of line, exception poison), constant addresses resolved at compile time (RAM: base +
  constant, no check; scratchpad and other pages: the page entry at a known index, no taken
  branch: the JIT sends every scratchpad access through its out of line page lookup), umull/smull,
  clz, VZIP for the unpacks. RE4 hot code, block by block: **11.1 ARM instructions per EE
  instruction inline** (`tools/eerec_report.py`); the JIT's 19.0 (`jit_arm_report.py`) counts its
  out of line paths too. The list walk loop block 0x1758C8: 4.3 against 6.9.

## Integration (next)

Single blocks keep most of the JIT's costs (every guest register stored at each exit, upper
halves included; VU0 flag rings updated per FMAC). The gains come from regions:
1. **Regions** (VuRec's `StitchRegion`, generalised to EE addresses): hot loops and hot chains of
   blocks along constant-nPC exits, one function; fields become SSA values across the region,
   stores only at exits, dead upper halves and flag ring slots removed by the optimizer.
2. **Entry**: the executor's EE dispatch checks an EeRec table at region entries; JIT links and
   indirect-dispatch entries into a region's start are removed so control reaches it through the
   executor; regions jump to each other through VuRec's chain table (EE PCs hashed, tag checked).
3. **Vita verify mode** (ARM code against the JIT, like `vurec=2`), then A/B.

## On the Vita (30 Nov 2026, night): run and verify modes, no gain yet

- `eerec=1` (run, off by default) / `eerec=2` (verify): hot block starts (the profiler's samples, as
  tier 2) get an EeRec block (`src/common/eerec/EeRecRun.cpp`): the JIT's region there
  (`CEeRegionBlock::Find`) or the single block, captured, converted, optimized, compiled by VuRec's
  back end in **JIT chain mode** (`ARM_OPTIONS::jitChain`: the JIT's chained prolog for C++ entries,
  then the link entry with the quota from r9; no callee-saved registers saved; continuing exits
  through link slots (`SetLinkSlot`, patch 0155) or the chained thunk; returns through the chained
  epilog; d12-d15 left to the JIT's clamp masks). Installed in place of the JIT's block like tier 2's
  regions (`CEeExecutor::TryEeRec`).
- **Verify on the Vita**: 0 mismatches on 861K executions in the first run; later runs show 1-ulp
  differences in VU0 vector results only, where the reference (the IR interpreter's scalar C++ on the
  EE thread, under the EE's round-toward-zero FPU mode) differs from NEON (round to nearest, as the
  JIT): the reference's artifact.
- **RE4 A/B (warm JIT cache, 120 s, steady fps)**: off 5.16-5.37; everything 4.71-4.96; regions only
  5.24 (EE 88 = off); single blocks only 4.95 (EE 99). Entry from C++ per block (first try) 4.71;
  JIT chain mode 4.76; link slots 4.96. Compiling costs 9-12 ms a game frame while blocks are built.
- **Why no gain**: one block at a time, EeRec pays the same per block costs as the JIT (every guest
  register and its upper half stored at each exit, nPC, quota) plus its entry/exit; the JIT's real hot
  path is shorter than `jit_arm_report.py`'s 19 (which counts its out of line code). Hot RE4 blocks
  do not loop on themselves (calls, returns, short loops of two blocks), so the self-loop stitching
  (in, entry nPC known) finds none.
- **What it needs next**: traces across calls and returns (inline jal/jr ra as tier 2 does), guest
  registers kept in host registers across the whole trace (stores only at trace exits), the VU0
  flag pipeline dropped where nothing reads it, cheaper entries (no frame when nothing spills).

## Traces (30 Nov 2026, late): exact, but slower and too heavy

- Built from the hot start breadth first over constant exits, calls (jal/jalr) and their return
  sites, code that has run only; members captured one by one (entry nPC said), stitched
  (`StitchRegion`, EE PC mask), fields promoted without a loop (`g_promoteStraight`: guest registers as
  SSA values, stored at the exits); the executor drops a trace when any member's code is written
  (`m_tier2Ranges`). Link slots only for exits to the first block's own next/branch targets, other exits
  through the indirect dispatch.
- **Vita verify** (reference: the stitched code before the optimizer): 182,651 executions, 0 mismatches.
- **RE4**: 24 blocks / 512 instructions per trace ran the Vita out of heap while compiling (20 MB
  spikes, a data abort on the GS thread); 8 / 192: 4.16 fps against 5.38, JIT 42 ms a game frame, heap
  still at 0 MB free at times, 1.4 MB of code, 30 inline ARM instructions per EE instruction.
- **Why**: every member keeps its quota check, and each such exit stores every promoted field inline;
  the IR grows through the optimizer (139K to 141K) instead of shrinking. To work, traces need shared
  out of line exit stubs (stores sunk there, one per exit kind), a quota check per trace loop or call
  instead of per block, and a compiler that fits in a few MB (the IR's per-instruction vectors, the
  optimizer's copies).

## Trace rework (1 Dec 2026)

- **Promotion off for traces** (`eerec_promote`, off; `VuRec::g_noPromote`): with it, every exit stored
  every promoted field (traces have loops, so promotion ran anyway): 22CFC0 went from 6,591 to 1,421
  inline ARM instructions (77 to 17 per EE instruction). Loads stay forwarded across the trace.
- **Exit blocks out of line** (JIT chain mode: blocks ending in Return laid out last).
- **Successors from the MIPS branch** (target, fall-through, call return site) instead of an
  optimizer run per member; `eerec_dump --trace` builds a trace on the PC (sizes, IR).
- **Background compiler**: the EE thread captures the members, a worker stitches, optimizes and
  compiles, then asks the executor again (`g_eerecBuild` pending result, patch 0155); installed only if
  the guest code is unchanged. Chained thunks made on the EE thread first.
- **RE4 (warm, steady fps)**: no promotion, compiled on the EE thread: 4.93 against 5.21, EE 86 against
  88, JIT 24 ms a frame; background compiler: 4.86 against 5.23, EE 88 = 88, JIT 8, but the worker
  takes CPU from the VU1 and GS threads (their waits grow). Compile cost: ~3 ms a trace on the PC,
  ~60 on the Vita (optimizer 57%, capture 15%, ARM 19%).
- **Where it stands**: EeRec's code runs as fast as the JIT's, not faster; compilation costs CPU that
  no thread has spare. A gain needs both faster code (the VU0 flag rings per FMAC, upper-half stores,
  quota/nPC per member) and compilation paid once (a persistent cache like the JIT's).

## Cache and code (1 Dec 2026, later)

- **Persistent cache**: traces go to the JIT cache file (category EERC, key: start, first block's
  code, settings); the record holds the members' ranges and guest code, checked before use, then the
  ARM code with relocations (handler and call pointers as movw/movt, exits as code words holding
  chained thunks). Warm runs load ~90% of traces (168 of 188); compiling then costs ~5 ms a frame.
- **Optimizer**: dead stores as a greatest fixed point (loops no longer stop them); stores dead on the
  hot way out of a block moved to its cold exit path (SinkStores); the EE's delayed branch
  (`nDelayedJumpAddr = c ? target : 1`, compared with 1) folded to a branch on c;
  nDelayedJumpAddr survives memory handlers. The quota does not: VuRec's exception poison after a
  handler sets its top bits.
- **Back end**: exits look the next block up in the indirect table inline (constant nPC: the entry
  found at compile time), so each exit's jump is predicted on its own; the quota in r9 as in the JIT.
- **RE4 (warm, steady fps)**: cache + optimizer + inline dispatch 5.14 against 5.10 (EE 87 / 88);
  plus quota in r9: 5.16 against 5.08 (EE 86 / 89). Promotion on again (exits out of line, cached):
  4.85-4.90, EE 102-104: still worse. Vita verify: 129,652 trace executions, 0 mismatches.
- **Why the gain is small**: EeRec runs ~40% fewer ARM instructions than the JIT on the same code,
  and EE time moves 2-3 ms. RE4's EE profile is flat (100 hottest 32-byte buckets: 50% of samples;
  400: 82%) and the traces cover about that much code, so the time is not instruction count:
  likely memory stalls (guest loads) and VU0 float latency chains. EeRec stays off by default.

## The other threads (to halve RE4, not covered by EeRec)

- VU1 worker: RE4's native skinning and world handler (116 ms) are RE4-only code: faster versions
  need the user's OK (general-purpose first). General: VIF unpack and DIRECT (36 ms).
- Emulation thread besides EE: VIF1 ring copy (22, zero-copy for unchanged REF chains), IOP (22,
  its own thread on core 3 once there is room), relay (15).
- GS thread: no single item; batching and the world path.
