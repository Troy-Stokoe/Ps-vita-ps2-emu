# Idea sweep, 6 Dec 2026: what limits RE4 at 5 fps, and untried general ideas

Five read-only reviews (VIF1 feeding, VU1 worker, EE, IOP, threading) against the RE4 gameplay
profile `runs/re4/sc2off/perf.csv` (current build, 5.08 game fps, about 197 ms per game frame).
Estimates are per game frame and mostly guesses until measured.

## What limits the frame rate

- **Emulation thread (core 0), 98.7% CPU, 185 ms busy.** EE JIT code 88; VIF1 feeding about 64
  (VIFcopy 21, VIFqueue 11, relayDirect 10, relayWorld 7, VU1quiet 6, other); IOP about 21.
- **VU1 worker (core 2), the other limiter.** Its sections say 165 ms busy, but its kernel CPU
  time is only 69%. The SPU2 mixer (`spu_core=2`, priority above the worker, 16% CPU) preempts
  it for about 27-30 ms a frame. Its real work is about 135 ms: VU1native 76 and VU1hle 43.
  Those two are RE4-only translations already in the tree (`Re4Skin`, `Re4Vu1Hle`).
- **GS thread (core 1)**: about 47-55 ms idle a frame. **Core 3**: about 80% free (`core3=1`).
- So a cut on the emulation thread alone turns into waits on the worker (VU1quiet). This is why
  `split_cold` (EE -3.6%) and earlier `iop_thread` gave no fps.

## Ranked

| # | Idea | Thread, estimate | Exact | Effort |
|---|---|---|---|---|
| 1 | **Move the SPU2 mixer off core 2** (`spu_core=3`, or 1). Settings only | worker -25 to 30; alone +3-6% fps | yes | hours |
| 2 | **Then A/B again the exact cuts that stalled**: `iop_thread=1 iop_core=3` (-20), `split_cold=1` (-3), `native_int`, `vif_dbf_predict`, `vu1_spin_us` | emulation 185 -> 150-160: about 6-6.3 fps | yes | 1-2 days |
| 3 | **Check the T1_COUNT idle triggers.** About 90% of EE slices end because a PC read T1_COUNT 5,000 times (`Ee_SubSystem.cpp:651-720` treats every T1_COUNT read as waiting). If they are timestamp reads, not poll loops, the guest is throttled: 2,900 instructions per slice x about 760 slices = the observed 3 vblanks per game frame. PC investigation first (log trigger PCs, loop or straight-line) | if false: 5-12 on emulation (fewer vblanks per frame) | changing it is not exact (timing) | 0.5 day check, 1-2 days change |
| 4 | **IOP import stubs resolved at compile time.** About 1,600 IOP module calls a frame each leave the JIT and run a scan plus map lookup (libsd is not HLE at all: `IopBios.cpp:201-203`). Start with CpuSuspendIntr/CpuResumeIntr inline (about 715 a frame) | emulation -2 to 3.5 (intrinsics alone -1 to 1.5) | yes | 1-2 days, then 4-6 |
| 5 | **Fewer, cheaper VIF1 ring records.** Batched publishing never applied to merged records (about 70%: `PublishHeld`, `Vpu.cpp:615`), so the earlier batching A/B barely tested it. Then many chain transfers per record. Then separate the two threads' fields onto their own cache lines (`Vpu.h:487-551`) | emulation -4 to 10, worker -5 to 10 | yes | 0.5 + 2-3 + 1 days |
| 6 | **GS mailbox sends**: batch on the sending side, or a single-producer ring with inline calls (no mutex, deque or std::function heap allocation per call; 1,380 calls at 2.4 µs each) | emulation -2 to 3.5 | yes | 1-2 days |
| 7 | **Linked block exits as a direct `B`** instead of `ldr pc, [pc,#-4]` plus a literal (about 300k block changes a frame). Bench a block chain first | EE -3 to 10 (guess) | yes | 0.5 day bench, 1-2 days |
| 8 | **Plain DIRECT (PATH2) packets parsed on the GS thread**, sent by reference into the ring | emulation -6 to 10, GS +4 to 6 | medium risk (GS call order) | 4-6 days |
| 9 | Per-slice housekeeping: pending-work masks for DMA, IPU, VIF and timers; the status-register std::map lookup per read | emulation -2 to 4 | yes | 1-2 days |
| 10 | IOP `CountTicks` driven by its next deadline; IOP idle-slice fast path; IOP I/O register page table | emulation -1.5 to 3 together | yes | 4-6 days |

Lower or later:
- VuRec computes MAC flags lazily at program end (general; Silent Hill 2 VU1-bound, about 0 for RE4).
- VuRec fast enough to retire `Re4Skin` (weeks; the only general route to the worker's 76 ms).
- V4 unpack in blocks of 4 (worker -1 to 4, probably memory-bound).
- Split VIFcmd's 11 ms by sampling first.
- Pooled XGKICK buffers.
- Per-site indirect dispatch.
- Scratchpad inline fast path (count first).

Not re-proposed (measured): VU1 programs on another thread (`vu_split`), VIF1 zero copy and
prefetching, smaller rings, decoding on the worker (E1), IOP thread on core 2, longer `ee_slice`,
`iop_rate=50`, and the EE code generation work (Thumb, layout, split, regions, tier 2, EeRec).

## Cheap measurements that would change the ranking

- The trigger PCs of T1_COUNT idles (#3).
- The worker's and emulation thread's scheduler state, extending `gs_wait_split`; the worker's
  semaphore sleep count (#1, `vu1_spin_us`).
- `iopIdleTicks` in perf.csv (how much of the IOP's 10 ms of code is real work).
- Finer scopes inside VIFqueue and VIFcmd.

## Notes on the rules

- The worker's two biggest sections are RE4-specific code already in the tree. Under "general
  only" they can't be tuned, only replaced by a general path (VuRec).
- Core 3 is used through the project's own core-3 module (`core3=1`, as in these runs). If that
  isn't acceptable under the kernel-plugin rule, idea 1 uses `spu_core=1` (the GS core) instead.

## Results (6 Dec 2026)

Measured on the Vita; details in docs/PATH_TO_30FPS.md ("idea sweep measured").
1: +4.6%, `spu_core=3` default. 2: `iop_thread` worse with the mixer on core 3. 3: not a throttle,
reverted. 4: exact, no gain (off). 5: VIFqueue -23%, no fps (off). 6: no gain, reverted.
7: +3% fps, EE -4% per cycle, on. 8: not attempted (the emulation thread no longer limits).
9: not attempted (4 ms). 10: not attempted (the IOP's time is interrupts).
