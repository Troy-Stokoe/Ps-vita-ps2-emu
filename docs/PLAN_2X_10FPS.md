# Plan: RE4 at 2x (10.4 game fps), Silent Hill 2 at 10 game fps (28 Nov 2026)

Goal set by the user on 28 Nov 2026: double RE4's frame rate (5.2 -> 10.4 steady game fps) and take
Silent Hill 2 to 10 game fps (1.82 today). Ideas are listed first, tried on the PC runner, then
measured on the Vita in batches.

## Where the time goes (Vita, all 28 Nov defaults, ms per game frame)

| | RE4 (5.20 fps, ~192 ms a frame) | SH2 (1.82 fps, ~550 ms a frame) |
|---|---|---|
| Emulation thread | 181: EE 87, VIF1 ring copy 22, IOP ~21, VIF queue 10, relay 14, waits ~10 | 535: waiting for VU1 281, EE 51, VU1 JIT 42, VU1 relay 37, VIF 33, GIF 25, other 29 |
| VU1 worker | 192 (23 idle): RE4 native skinning 74, RE4 world handler 42, unpack 19, DIRECT 17, VIF cmds 11 | 547 (129 idle): VIF commands 365 (= its VU1 programs in the generic JIT), unpack 30, kicks 19 |
| GS thread | 190 (43 idle): feedWrite 16, retained world 13, world draws 11, registers 11, read-backs 9 | 548 (369 idle): texHash 40, feedWrite 39, vertex 26, registers 22, glDraw 19, addvertex 17 |

Targets per game frame: RE4 ~96 ms on every thread; SH2 ~100 ms on every thread. Both need large
cuts on all three threads, not one.

## SH2's VU1 code (PC, `--vu-block-counts --vu-no-loop-variant`, `tools/vu_block_report.py`)

- 3.3 M VU1 cycles a game frame; 163 M block executions in the run, 19 pairs each; 99% end at a
  branch (short loops of two blocks: e.g. 0x0408-0x0524 then 0x0528-0x053C back).
- The Vita's JIT makes **38.2 ARM instructions per VU pair** (each block's own code, weighted by
  executions): address/constant setup 25.5%, context loads/stores 17.3%, vector math 16.8%, VF
  loads/stores 13.8%, other integer 12.5%, flags 7.9%, clamps 4.7%.
- Ceilings measured on the existing JIT: perfect cross-block flag liveness -5%; no clamping -5%.
- Seen in the code: every VF operand loaded from and stored to the context; MINI/MAX ~30 NEON
  instructions (exact integer ordering); flag values looked up in the 8-slot timing pipeline by an
  8-step loop; ~80 instructions of entry stall checks and exit per block.

## Ideas, largest first

| # | Idea | Thread | Size (est.) | General? |
|---|---|---|---|---|
| S1 | New VU recompiler: VF/VI registers in host registers across a block (all usable NEON registers), pipeline timing resolved at compile time, flags computed only when read, falls back to the existing JIT for anything it does not handle; checked by running both on the same state (Vu1Verify-style) | VU1 worker (SH2 365 ms) | 2-3x on VU1 code | yes: every VU1 game |
| S2 | Two-block loops compiled as one (A -> B -> A), extending the existing self-loop copy | VU1 worker | part of S1 | yes |
| S3 | Cheaper MINI/MAX, MAC flag packing, flag pipeline lookup in the existing JIT | VU1 worker | 5-15% | yes |
| S4 | PATH1 packets (XGKICK) handed to the GIF without the EE thread | emulation thread (SH2 VU1 relay 37 + GIF 25) | up to ~60 ms SH2 | yes |
| S5 | Texture hashing only for pages written since the last hash | GS (SH2 texHash 40) | ~30 ms SH2 | yes |
| R1 | RE4's native skinning and world handler with NEON throughout | VU1 worker (RE4 116 ms) | 30-50%? | **RE4 only: needs the user's OK** |
| R2 | VIF1 ring: REF chains from unchanged memory not copied | emulation (RE4 22 ms) | up to 22 ms | yes, needs EE write tracking |
| R3 | IOP on core 3 again once the other threads shrink | emulation (RE4 ~20 ms) | ~20 ms | yes |

Measured and dropped (28 Nov): cross-block EE register liveness (<1 ms), gs_shaders, jit_regions,
tier2, readback_finish (costs), pump_keep_batch, IOP thread now, adaptive SPU2 IRQ, batched VIF1
publication, prefetches.

## Honest outlook

SH2 at 10 fps needs VU1 ~3.6x faster, the emulation thread ~2.5x and the GS thread ~1.8x at once;
VitaSX2's README reports 2-9 fps for retail games on the same hardware. RE4 at 2x needs every thread
halved, and two of its largest items (116 ms) are RE4-specific code. The plan above is the best
order found; each step is measured and reported as it lands.
