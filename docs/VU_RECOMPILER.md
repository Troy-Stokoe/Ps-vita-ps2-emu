# VuRec: a new VU1 recompiler (design, 28 Nov 2026)

Decided by the user on 28 Nov 2026: a fully custom VU1 recompiler, no shortcuts. Goal: VU1 programs
several times faster on the Vita for every game (Silent Hill 2's wall: 365 ms a game frame in the
generic JIT, 38 ARM instructions per VU instruction pair, 17% of them vector math).

## Why the existing JIT cannot get there (measured, docs/PLAN_2X_10FPS.md)

Play's VU JIT emits Jitter IR per instruction: every VF/VI operand is loaded from and stored to
the context, and the VU's timing (FMAC stall slots, pipeTime, the Q/P pipelines, the 8-slot MAC,
sticky and clip flag pipelines) is kept up to date at run time, instruction by instruction.
On SH2's hot code, the ceilings of every change inside that design were measured on the PC:
12 NEON registers -2%, perfect flag liveness -5%, no clamping -5%, no register aliasing -4%.

## Specification

**Bit-exact with Play's VU JIT**, block by block, including its approximations: the FMAC stall
model (three pending-write slots), the integer branch delay handling (savedIntReg,
savedNextBlockIntReg*), the "special integer loop" case, XGKICK deferred by one pair, a branch in
a delay slot, an E bit in a delay slot, clamping per instruction as Play does it (ADD clamps fs,
MADD fs and a broadcast ft, ...), deferred sticky flags. Blocks of the two compilers run side by
side, so the state a block leaves must be the same.

State compared after a block (the contract): nPC, nDelayedJumpAddr, nHasException, cycleQuota,
VF0-31, ACC, Q, I, P, R, CF, MF, SF, DF, T, VI0-15, pipeQ, pipeP, the pipeMac/pipeSticky/pipeClip
values visible at every pipe time from the block's end on, pipeFmacWrite, pipeTime, savedIntReg*,
savedNextBlockIntReg*, xgkickAddress, VU1 data memory, and the XGKICKs made (address, order).
Block-local temporaries (nCOP2VF_PreUp/UpRes, m_vuSticky*) are not part of it.

## Architecture (src/common/vurec/)

1. **Front end** (decode, analysis): a block as Play partitions it (to a branch and its delay
   slot, an E bit and the pair after it, a D/T bit). Each pair is decoded into upper/lower
   operations with their operands. The VU timing is simulated at compile time: pipeTime offsets,
   FMAC stalls, when Q and P results land, when flag results become visible. Only what depends on
   the state at block entry (pending writes from the previous block, Q/P in flight, flag pipeline
   contents) stays a run-time question, asked once.
2. **IR**: SSA-like values (128-bit vectors, 32-bit integers, floats) and explicit context
   loads/stores, memory accesses, kicks and exits. Each VU instruction expands into IR with Play's
   exact operation order (clamps, mul then add, FTZ behaviour of the target).
3. **Passes**: flag liveness across the whole block and across blocks of one program (flags
   computed only where some reader sees them), dead VF/VI writes, constant pipeline state, copy
   propagation. Later: loops of several blocks compiled as one region.
4. **Backends**:
   - **IR interpreter** (C++): runs on the PC; the reference for verification and a fallback.
   - **AArch32/NEON** (Play's CAArch32Assembler): VF in q registers, VI in r registers for the
     whole block, linear-scan allocation with spills, write-back at exits.
5. **Fallback**: a block with anything not handled yet stays with the existing JIT.

## Verification

- **PC** (`--vurec-verify`): VU blocks unlinked; each block VuRec accepts runs on a copy of the
  state through the old JIT and through the IR interpreter; everything in the contract is
  compared; the first mismatches are logged with the block, pair and field. RE4 and SH2 runs from
  boot to gameplay, and the VuTest suite.
- **Vita** (`vurec_verify=1`): the same with the ARM backend instead of the interpreter (qemu does
  not run under WSL1, so ARM code is checked on the device).
- Then A/B in gameplay, both games.

## Stages

1. Front end, IR, interpreter, PC harness; FMAC arithmetic, loads/stores, integer ops, branches.
2. All flags and pipelines (MAC, sticky, clip, status; Q, P; EFU), XGKICK, E/D/T bits, the
   integer branch delay cases. Coverage of every block in RE4 and SH2.
3. Passes (liveness, dead writes, pipeline constants).
4. ARM backend and register allocation; Vita verify; first A/B.
5. Block linking, multi-block loop regions, scheduling for the Cortex-A9.

## Status (29 Nov 2026)

On by default on the Vita (`vurec=1`). SH2 gameplay (state_gp, 120 s A/B, same eboot):
1.83 to 2.05 game fps, VU1 worker VIFcmd 353 to 301 ms a game frame. RE4 unchanged
(its VU1 work is native or HLE). Bit-exact against Play's JIT: PC (interpreter, SH2 to
vblank 2500, 7.1M block executions, plus the pipeTime wrap test) and Vita (`vurec=2`,
ARM code against the JIT, 0.6M executions per run).

What it does now:
- Capture of Play's VU front end IR, SSA conversion, optimizer: forwarding and dead
  stores across blocks, global CSE, vector folds, flag ring slots disambiguated
  ((x + c) & 7 of one value), lane inserts, wrap-guarded pipeTime compare folding,
  fields as SSA values with phis in loop functions (Braun et al.).
- AArch32/NEON back end: linear scan over the RPO layout with block liveness, phi moves,
  rematerialization (constants, fields nothing writes), fused compare/select, NEON
  immediates, shift-only flag packing; float operations are the JIT's own instructions.
- Cortex-A9 list scheduler (vurec_sched=6).
- Chaining (one frame per chain, nPC table) like Play's linked blocks; regions of blocks
  (vurec_regions, built from the run's successor profile; no gain measured yet: chaining
  already removed the boundary cost).

Measured on the device (vurec=3 bench, SH2's hottest block): flag computation 31%, clamps
18%, flag ring bookkeeping 17% of the code's time; the VU math under a quarter. The next
gains need flags and pipeline state proven dead across blocks (program-level analysis),
not instruction count: the A9 runs this code latency-bound (2+ cycles per instruction).
