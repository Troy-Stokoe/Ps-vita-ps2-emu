# VitaStation2 compatibility

## The top 50 PS2 games without a Vita version

The 50 best-selling PS2 games ([Wikipedia's list](https://en.wikipedia.org/wiki/List_of_best-selling_PlayStation_2_video_games))
after removing games that have a Vita version (Final Fantasy X/X-2 HD,
Metal Gear Solid 2 and 3, God of War 1 and 2, Jak and Daxter, Ratchet &
Clank 1-3) and games that need a PS2 peripheral (EyeToy: Play, Guitar Hero
II and III). Silent Hill 2, the game VitaStation2 has been developed and
measured with, is added at the end.

**Play! core** is the game's best status in the
[Play! compatibility tracker](https://github.com/jpd002/Play-Compatibility)
(the emulator VitaStation2 is built on), looked up November 2026:
*playable* (start to finish), *in game* (gets into gameplay, with known
issues), *intro* (stops early), *untested* (no report). A game can't work
better on the Vita than in the core, so this sets the ceiling; speed then
decides how playable it is.

**Measured** is filled in from `tools/vitalab_compat.sh` runs on a real
Vita (`docs/perf/compat_runs.csv`). Only Silent Hill 2 has been measured so
far.

| # | Game | Play! core | Measured on a Vita |
|---|---|---|---|
| 1 | Grand Theft Auto: San Andreas | in game | - |
| 2 | Gran Turismo 3: A-Spec | in game | - |
| 3 | Grand Theft Auto: Vice City | intro (US release in game) | - |
| 4 | Gran Turismo 4 | in game | - |
| 5 | Grand Theft Auto III | in game | - |
| 6 | Tekken 5 | playable | - |
| 7 | Final Fantasy XII | playable | - |
| 8 | Kingdom Hearts | playable | - |
| 9 | Kingdom Hearts II | playable | - |
| 10 | Dragon Quest VIII | playable | - |
| 11 | Madden NFL 2005 | untested | - |
| 12 | Tekken 4 | playable | - |
| 13 | Tekken Tag Tournament | playable | - |
| 14 | Madden NFL 2004 | untested | - |
| 15 | Madden NFL 06 | untested | - |
| 16 | Need for Speed: Underground | in game | - |
| 17 | Star Wars: Battlefront | playable | - |
| 18 | Star Wars: Battlefront II | untested | - |
| 19 | Medal of Honor: Frontline | playable | - |
| 20 | Lego Star Wars: The Video Game | in game | - |
| 21 | Pro Evolution Soccer 3 (Winning Eleven 7) | playable | - |
| 22 | Star Wars: Episode III – Revenge of the Sith | in game | - |
| 23 | Madden NFL 2003 | untested | - |
| 24 | Pro Evolution Soccer 4 (Winning Eleven 8) | in game | - |
| 25 | The Getaway | in game | - |
| 26 | Sonic Heroes | in game | - |
| 27 | WWE SmackDown! vs. Raw 2006 | intro | - |
| 28 | Pro Evolution Soccer 2008 | untested | - |
| 29 | Pro Evolution Soccer 2 (Winning Eleven 6) | untested | - |
| 30 | Spider-Man | playable | - |
| 31 | Madden NFL 07 | untested | - |
| 32 | SOCOM U.S. Navy SEALs | intro | - |
| 33 | Crash Bandicoot: The Wrath of Cortex | in game | - |
| 34 | Ace Combat 04: Shattered Skies | in game | - |
| 35 | Dragon Ball Z: Budokai | playable | - |
| 36 | The Simpsons: Hit & Run | in game | - |
| 37 | Need for Speed: Most Wanted | in game | - |
| 38 | Medal of Honor: Rising Sun | in game | - |
| 39 | The Lord of the Rings: The Two Towers | in game | - |
| 40 | Driver 3 | in game | - |
| 41 | Dynasty Warriors 4 | playable | - |
| 42 | Tony Hawk's Underground | intro | - |
| 43 | Tony Hawk's Pro Skater 3 | in game | - |
| 44 | Devil May Cry 3: Dante's Awakening | playable | - |
| 45 | Madden NFL 2002 | untested | - |
| 46 | Resident Evil 4 | playable | title menu 53 fps, intro 14 pictures/s, real-time 3D drawn at about 1 fps ([notes](RE4.md)) |
| 47 | Dynasty Warriors 3 | playable | - |
| 48 | The Simpsons: Road Rage | playable | - |
| 49 | Ratchet: Deadlocked | intro | - |
| 50 | SOCOM II U.S. Navy SEALs | untested | - |
| - | Silent Hill 2 | playable | boots, menus at 8-32 fps, opening movie 14.8 emulated fps (Nov 2, before the movie HLE and the menu and JIT work) |

**Core status across the 50:** 17 playable, 19 in game (counting Vice
City's US release), 4 intro, 10 untested (all six Madden releases,
Battlefront II, PES 2 and 2008 and SOCOM II have no tracker reports at all).
So 36 of the 50 get into gameplay in the core today.

## Beyond the top 50

Well-known PS2 games without a Vita or PSP version, from the same tracker.
(Persona 3 and 4, Odin Sphere and Disgaea 1-2 are playable in the core too
but already have versions that run on a Vita.)

| Play! core | Games |
|---|---|
| playable | Shadow Hearts, Shadow Hearts: Covenant, Viewtiful Joe, Viewtiful Joe 2, Prince of Persia: The Sands of Time, Grandia II, Dragon Ball Z: Budokai Tenkaichi 3, Shin Megami Tensei: Digital Devil Saga 1 and 2 |
| in game | Katamari Damacy, Okami, Ar tonelico I and II, Atelier Iris 1-3, Suikoden V, Rogue Galaxy, Dark Cloud, Dark Cloud 2, Klonoa 2, Ico, Bully, Xenosaga I-III, Grandia III, Grandia Xtreme, Burnout 3, Shin Megami Tensei: Nocturne, Onimusha 2, Psychonauts |
| intro | Prince of Persia: Warrior Within and The Two Thrones, Final Fantasy XI |

**Best bets on the Vita:** turn-based RPGs that are playable in the core:
they stay enjoyable below full speed, where action games don't. From both
lists: Dragon Quest VIII, Final Fantasy XII, Kingdom Hearts I and II,
Shadow Hearts and Covenant, Grandia II, Digital Devil Saga 1 and 2.

## What to expect on the Vita

Speed is the limit, not the core: the Vita's 444 MHz Cortex-A9 executes
5-8 ARM instructions per PS2 instruction today (README, performance gap),
and Silent Hill 2 runs at roughly a third of full speed. Commercial 3D
games should be expected to boot and run, but slowly, until the work in
docs/ROADMAP.md (Library-wide plan) lands:

| Bottleneck | Typical games | What closes the gap |
|---|---|---|
| EE (game logic, physics) | GTA III / Vice City / San Andreas, Driver 3, The Getaway, Battlefront | On-device tier-2 recompiler and the persistent JIT cache (docs/AOT_TRANSLATION.md) |
| VU1 (3D geometry) | Gran Turismo 3/4, Tekken, Dynasty Warriors, Ace Combat | VU1 microprograms on the Vita's GPU |
| GS (fill, effects) | Final Fantasy XII, Kingdom Hearts, Silent Hill 2's fog | GPU renderer work: menus already 2-3x cheaper; effect detection |
| Movies | Every game with FMVs (libmpeg) | Native movie decoder (`mpeg_hle=1`, being finished) |
| Scene loads | All | Persistent JIT cache (stalls once per game instead of every load) |

## Running a compatibility test

With Vita Lab connected and games in `ux0:data/VitaPS2/games/`:

```bash
bash tools/vitalab_compat.sh runs/compat 300
```

Each game is booted, played for 300 seconds with START and CROSS pressed
now and then, and recorded (screenshots, perf.csv, crash dumps). The result
goes into `docs/perf/compat_runs.csv`: crash / no-boot / boots, seconds to
the first frame, median emulated and shown fps, EE / VU1 / GS-wait shares
and JIT cost per block. First-boot tuning runs during these sessions, so
the numbers are each game's tuned speed.

## Measured runs

Latest run of each game (tools/vitalab_compat.sh).

<!-- compat-runs-start -->

| Game | Serial | Result | First frame (s) | Emulated fps | Shown fps | EE % | VU1 % | GS wait % | JIT ms/block | Date |
|---|---|---|---|---|---|---|---|---|---|---|
| Midnight Club 3 - DUB Edition Remix (USA) | - | no-boot | - | 1.0 | 0.0 | 2.2 | 0.0 | 0.0 | 2.22 | 2026-11-03 |
| Resident Evil 4 (USA) | - | boots | 15.5 | 3.0 | 1.0 | 4.3 | 0.1 | 0.0 | 3.48 | 2026-11-03 |
| TimeSplitters (USA) (v2.00)/TimeSplitters (USA) (v2.00) | - | boots | 31.8 | 58.9 | 0.0 | 5.3 | 0.9 | 0.0 | 2.29 | 2026-11-03 |

<!-- compat-runs-end -->

## Game sweep, December 2026

Seven games, 120 s each on the Vita, before and after patch 0176. The runs were made with `runs/sweep/sweep.sh`, and the
reports are the profiler's report.md. "VM fps" is the boot phase's emulated rate (the menus
row where there is one). The first run of a game after a new build compiles everything (30-65 s
of JIT); a second run compiles almost nothing. So each pair below is cold vs cold or warm vs
warm. Silent Hill 2, Yakuza and TimeSplitters were cold in the "before" sweep, and the table compares them cold.
Their warm runs (after) show what the persistent JIT cache alone is worth.

| Game | First picture (s) before / after | VM fps before / after | Shown fps before / after | Notes |
|---|---|---|---|---|
| Namco Museum | none / 6.9 | - / 16.7 | 0 / 7.7 | Fixed: memory card check, title, menu and in-game Pac-Man draw (warm) |
| Shrek 2 | 3.8 / 3.8 | 9.0 / 10.5 | 1.8 / 1.9 | RotateThreadReadyQueue calls 4.2M -> 1.1M (warm) |
| Silent Hill 2 (cold) | 21.5 / 21.5 | 12.9 / 12.8 | 6.2 / 6.2 | Unchanged. Warm: first picture 12.1 s, movie at 54 s instead of 109 s (9.7 vs 2.1 emulated fps), reaches the inventory screen |
| Yakuza (cold) | 25.3 / 54.9 | 16.8 / 12.7 | 0 / 0 | No picture on the Vita (the PC shows 873 frames in the same build). The "before" run compiled 37 s, the after run 65 s (its cache was partly warm before). Warm: first picture 6.1 s, 26.2 VM fps |
| TimeSplitters (cold) | 7.3 / 7.3 | 31.0 / 31.8 (menus) | 30.3 / 31.1 | Unchanged. Warm: first picture 4.5 s, menus 39.8 VM fps |
| Sonic Riders | 6.2 / 6.3 | 35.0 / 34.9 (menus) | 33.4 / 33.3 | Unchanged (warm) |
| BMX XXX | 4.3 / 3.7 | 18.2 / 17.5 | 16.3 / 15.7 | Unchanged (warm; GPU bound: UI/GPU 75%) |

What patch 0176 changes:

- **Code overwritten after FlushCache(2).** The Vita has no page protection, so writes over
  compiled EE code were never seen. Namco Museum's loader flushes, copies the game over 0x100000
  and jumps there; the Vita ran the loader's old blocks (wrong gp, no picture). The pages that
  blocks were compiled from are now noted, and an instruction-cache flush drops their blocks.
  Unchanged code comes back from the block cache without compiling. RE4: 2 flushes in 3000 frames,
  0.25 ms. Host test of the Vita's path: `--no-write-protect`.
- **Semaphore groups.** The idle detector now recognises a thread polling up to 4 semaphores in turn,
  not only one (Namco Museum: 72M -> 0.5M WaitSema/PollSema calls, 150 vs 56 fps on the PC).
  `sema_group_idle=0` / `--one-sema-idle` turns it off.
- **Yield loops.** When up to 4 threads hand over to each other with RotateThreadReadyQueue,
  over 1000 rotations with 100 between interrupts, the slice is counted as idle (Shrek 2: 70.5 vs
  48.5 fps on the PC, same 1406 frames shown). `yield_idle=0` / `--no-yield-idle` turns it off.
- RE4 is unchanged (PC: 123.1 vs 121.4 fps; the same syscalls).

Debugging aids: `syscall_trace=N` / `--syscall-trace N` prints the first N kernel calls and
thread switches. syscalls.txt now has a "code invalidations" line.

Still open: Yakuza draws nothing on the Vita (the "first picture" is a black frame), SH2's movie runs below full speed, and Sonic Riders and TimeSplitters menus run at 35-40 fps.

### Patch 0177: GIF DMA past a stalled VIF1, PollSema loops, timeout polling loops

- **GIF DMA past a stalled VIF1 packet.** With asynchronous VIF1 (the Vita default, `--mtvu` on the
  PC), GIF DMA (PATH3) transfers are queued in the VIF1 ring behind the VIF1 data sent before them.
  When a VIF1 packet stopped on an interrupt (i-bit), the GIF DMA data behind it never reached the
  GIF. On the hardware the GIF DMA channel runs while VIF1 is stopped, and games wait for it:
  Yakuza's VIF1 handler resumes VIF1 (FBRST.STC) only after the GIF DMA end handler has moved a
  counter (black screen), and Sonic Riders froze on the SEGA / Sonic Team logo (the Vita then died
  with an undefined-instruction abort). The worker now hands GIF DMA records queued behind a
  stalled packet (ring and overflow queue) to the GIF, in their own order; MSKPATH3 still holds them.
  PC, `--mtvu`, 1800 frames: Yakuza 0 -> 872 shown (873 with synchronous VIF1), Sonic Riders
  421 -> 1781 shown; RE4, BMX XXX and Shrek 2 unchanged (no record passes). `path3_past_stall=0` /
  `--no-path3-past-stall` turns it off.
- **PollSema loops.** A thread polling the same semaphore from the same call site 100 times in a
  row, with no interrupt, thread switch, signal or wait in between, is idle. Sonic Riders' menus:
  PollSema calls 12.6M -> 0.31M over 45 s on the Vita, menus median 20 -> 30 VM fps (27 average,
  same screens: memory card check, title, main menu). `pollsema_idle=0` / `--no-pollsema-idle`.
- **Polling loops over several blocks with a timeout counter** (sceGsSyncPath's waits on the GIF
  and VIF1 DMA channels) are compiled as idle like the one-block idle loop. Only loops that read
  memory, store nothing, leave on what they read and compare any counter with a bound qualify.
  `poll_loop_idle=0` / `--no-poll-loop-idle`. No change measured on the PC (RE4, Shrek 2, Sonic).
  **Off by default since 2026-12-12** (`poll_loop_idle=1` / `--poll-loop-idle` turn it on): on the
  Vita it took Resident Evil 4's gameplay from about 4 to 0.5 game fps. Emulated time ran about
  2.5 times faster (27 against 11 VM fps) while the game drew almost nothing, with three times the
  IOP dispatches; turning it off brought back 3.9 game fps from the same state. The setting is
  decided when a block is compiled, and the JIT cache did not record it, so `poll_loop_idle=0`
  tried on a warm cache changed nothing. The cache fingerprint now includes `poll_loop_idle` and
  `poll_loop_calls`. Found by bisecting on the Vita: 85ab85e and 18fc9df about 4 game fps,
  31855ad (this change) and later about 0.5.
- **WaitPath3Delivered** (each idle EE slice) answers without reading the clock when VIF1 is
  stalled or nothing is outstanding; the clock costs several microseconds a read on the Vita.

Sonic Riders now reaches its main menu on the Vita; Yakuza is still to be measured there.

### Sonic Riders out of memory on the Vita (std::bad_alloc)

Sonic Riders crashed on the Vita (`terminate: std::bad_alloc`) about 100 s into the sweep, on its
course select screen. The heap (240 MB) went from 165 to 235 MB within a few seconds of heavy
texture decoding there.

- **GPU textures held to a byte budget** (`gpu_texture_budget_mb`, 96 by default; `--gl-texture-budget`
  on the PC). The textures uploaded from GS memory were bounded only by number: over 512, those not
  bound for 8192 binds went. A texture whose contents change keeps leaving a new entry under its new
  contents, and on the PC (`--hw`) Sonic Riders' menus held 2664 of them, 1.4 GB. Past the budget the
  least recently used now go at the next flip (no draw pending then), down to 3/4 of it. Same
  pictures on the PC with and without the budget (Sonic Riders, 7000 frames, `--hw`).
  On the Vita, same run (120 s, the sweep's presses) with `alloc_track=1`: no budget, heap 167 -> 235
  MB and std::bad_alloc on course select; with it, heap flat at 165 MB through the end (GPU textures
  peak 100 MB, 187 evicted). The extra heap was not in blocks over 256 bytes (the tracker below saw
  none of it), so where the CPU memory went is not identified, but it grows and stops with the GPU
  textures.
- **Lazy texels held to the texture cache's 48 MB budget** (`texture_lazy_budget`, on;
  `--no-lazy-budget`). Since lazy texels, an entry's texels counted when first decoded, but the budget
  was only checked when an entry was made; decoding now evicts the least recently used other entries
  holding texels. On the PC Sonic Riders' cache peaked at 50 MB either way, so this is a bound, not
  the fix.
- **`alloc_track=1`** (Vita, diagnostics; off by default): blocks over 256 bytes (operator new, and
  malloc, realloc, calloc and memalign through `-Wl,--wrap`) are noted with their caller, and
  `bigalloc.txt` gets the heap, GPU texture and texel peaks and the 16 callers holding the most, every
  5 s (`tools/vita_game_test.sh` fetches it). Caller addresses are run time ones; `base=` is
  FastNewBigReport's.
- **Vita sweep (fix8 vs fix5, 500 MHz, 120 s each):** Sonic Riders no longer crashes (menus 21.8
  emulated fps, now reaching course select; fix5 26.3 before its crash at about 100 s). Yakuza 11.9
  (12.2), Shrek 2 10.8 (10.7), BMX XXX 18.1 (18.3), TimeSplitters menus 39.9 (32.4), Namco Museum
  17.5 (16.6). Silent Hill 2's movie phase read 6.5 (9.5), but that run played the intro movie (24
  MPEG pictures/s decoded against 6) where fix5 sat in the menus: other content, not a slowdown.
