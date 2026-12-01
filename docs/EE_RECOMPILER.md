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

## The other threads (to halve RE4, not covered by EeRec)

- VU1 worker: RE4's native skinning and world handler (116 ms) are RE4-only code: faster versions
  need the user's OK (general-purpose first). General: VIF unpack and DIRECT (36 ms).
- Emulation thread besides EE: VIF1 ring copy (22, zero-copy for unchanged REF chains), IOP (22,
  its own thread on core 3 once there is room), relay (15).
- GS thread: no single item; batching and the world path.
