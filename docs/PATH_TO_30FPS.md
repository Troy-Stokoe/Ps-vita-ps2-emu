# Resident Evil 4: what it takes to reach a locked 30

_Written by Fable 5.2 on 2026-11-16 from the repository at `20875f2`, after reviewing [PERF_WORK_NOT_DONE.md](PERF_WORK_NOT_DONE.md). Nothing here was run on a Vita and nothing was built. Figures called "measured" are the sessions' own; everything called an estimate is mine._

**Gate results (16 Nov, on the Vita; details in [PERF_WORK_NOT_DONE.md](PERF_WORK_NOT_DONE.md), "Gates G0-G3"):** G0: per game frame the GPU thread uses about 470 ms of CPU, the emulation thread about 300 ms, VU1 about 245 ms. G1: the ceiling is about 3.2 game fps (1.9x today), with the emulation thread the wall, so the EE work is as urgent as the renderer. G2: EE game time is spread: top 20 functions 53% of game code, top 50 76%. G3: 93.6% of VIF1 bytes repeat at the same address with the same data from one game frame to the next, so W2 can key by address. Also measured: one world batch per draw costs about 5% in totals, not a quarter (steady rates equal).

## The answer

The steps in the review (second half of this file) do not reach 30. They remove the renderer's wall, which is necessary. By my estimate they leave the game somewhere near 10 frames a second, because the emulation thread and the VU1 thread are also several times over their budgets.

A locked 30 needs three things together. Each one removes work the Vita cannot afford, instead of making that work faster:

1. **Geometry stays on the GPU.** World and character vertex data is uploaded once and drawn from there. No thread touches a vertex on a normal frame.
2. **The game's hottest functions run as native code.** The EE recompiler cannot bring about 100 ms of game code per frame down to about 20 ms. Native replacements of the top functions, checked automatically against the recompiler, can.
3. **Draws go to the GPU through GXM directly** once geometry is retained, because a draw through vitaGL costs about 20 µs today (my arithmetic, in W6).

Two of the three are unproven here: whether RE4's EE time is concentrated in few enough functions (gate G2), and whether the GPU and the draw path keep up at full rate (gate G4). Both gates are cheap. Run them before the long work, and stop to re-plan if either fails. If the EE cannot reach 30 updates a second, there is no way to a locked 30 at correct game speed, and the fallback section says what is still reachable.

## The budget

At 30 frames a second each thread has 33 ms per game frame: 14.8 million CPU cycles on a 444 MHz core.

| Thread | Budget | Today on the Vita | Target |
|---|---|---|---|
| GPU thread (core 1) | 33 ms | About 530 ms: 948 ms a second in the pump at about 1.8 game fps (measured 16 Nov) | 25 ms |
| Emulation thread (core 0) | 33 ms | About 437 ms at 2.28 game fps (measured 17 Nov, E1 below): game code 85, waiting for VU1 97, queueing VIF1 data 66, relaying VU1 output 64, waiting for the GS thread 59. Not the limit: it waits 150 ms or more of each game frame | 28 ms |
| VU1 thread (core 2) | 33 ms | About 380 ms busy of 437 (measured 17 Nov): programs 299 (skinning 91% of the cycles), unpack 63, DIRECT 20; idle 57. With native skinning (W3, 23 Nov): skinning 70, idle 85 of ~420 | 25 ms |
| Core 3 | Shared with the system | Audio output and the profiler | Background checks |

What one game frame carries at the gameplay start (from the docs' counts):

- About 160,000 world vertices in 1,800 runs of the world program (790 runs and 70,000 vertices per vblank, 2.3 vblanks per game frame).
- About 3 MB of VIF1 data in about 6,900 DMA transfers (1.2 GB and 2.7 million transfers per 393 game frames).
- About 130 small textures streamed through the same GS memory slots.
- VU1 cycles: the world loop about 63%, skinning about 24%, everything else 13% (my arithmetic from the 10 Nov statistics).

The targets leave headroom on purpose. "Locked" means the slowest frame fits, not the average one.

**Done** means `game_fps` holds 30 over the scripted walk with the frame limiter on, each thread is under its target, and the audio does not underrun.

## Gates: measure before building

Each gate is hours of work. G0 to G3 come first; G4 and G5 follow the first work packages.

| Gate | What to run | What it decides |
|---|---|---|
| G0 | CPU milliseconds per game frame for the three threads, with RE4's profile. The `threads` column and `game_fps` give it. Also compare the GPU thread's CPU share with `gpu_pump_ms`, which is elapsed time | The real size of each gap. If the GPU thread's CPU share is well below 95%, part of its time is waiting inside vitaGL, not work |
| G1 | A ceiling run: a switch that makes the GPU thread drop every draw and transfer | The frame rate the EE, IOP and VU1 allow today. If it is under 5, the EE work below is as urgent as the renderer and should start at once |
| G2 | `ee_hot_after` in gameplay on the Vita, with the addresses grouped by RE4's symbol table | Three numbers: the share of EE time in the top 20 functions, the share inside the game's draw phase, and the share in VU0 (COP2) code. They decide E3, E5 and E4 |
| G3 | A log of the EE source address and length of each VIF1 transfer for two frames in a row | Whether geometry can be keyed by address (W2). If the addresses do not repeat, key by a hash of the packed data |
| G4 | After W2: replay one frame's retained draws with nothing else running, as fast as they go | Whether the GPU and the draw path manage 30. Under 40 replays a second means W6 is needed before anything else |
| G5 | R2's experiment on the PC runner: skip the game's draw phase on odd ticks | Whether the fallback exists |

**How to read G2.** Assume an overlay runs ten times faster than recompiled code (my assumption) and game code is 100 ms per game frame today (my estimate). Overlays covering 70% of EE time then leave about 37 ms, 85% leaves about 24, and 90% leaves about 19. The budget needs about 90%. If a workable number of functions cannot cover that, a true 30 depends on R2 as well.

## Work packages

Each package names the budget line it serves, the place in the code, and the test that says it is done. "All games" marks work that helps the whole library.

### GPU thread: from about 530 ms to 25 ms

**W1. No round trips in a steady frame (all games).**

- **Why:** target uploads, read-backs, new targets and relayouts are 297 of the thread's 948 ms a second (measured).
- **How:**
  - Pool the target objects. `AllocateTargetGl` (`src/gs/hw/GSH_Hardware.cpp:758`) builds a texture, a depth buffer and a framebuffer for every new target, about 19 ms each.
  - List the passes that still cause the two uploads and two read-backs per frame with `gs_diag`.
  - Remove each one: a skip rule in the profile if it is an effect, or a conversion on the GPU. `CanRelayout` (`GSH_Hardware.cpp:650`) refuses a 16-bit view of a 32-bit buffer today.
  - If the depth blur is wanted back later, vitaGL can expose a framebuffer's depth as a texture (`vglTexImageDepthBuffer`, read in vitaGL's source, untested here).
- **Done when:** `gpu_rt_up`, `gpu_rt_dl` and `f_targets_new` are 0 in steady gameplay.

**W2. World geometry stays on the GPU.** This is the largest single step for all three threads.

- **Why:** each world vertex is copied or converted at least five times per frame on three threads: the copy into the P1 queue (`CVpu::QueueVifData`), the unpack, the copy into `WORLD_BATCH::raw` (`src/gs/Re4Vu1Hle.cpp`), the conversion in `DrawWorldBatch` (`GSH_Hardware.cpp:2267`), and vitaGL's copy at the draw.
- **Step a, the shader:**
  - Give the GPU homogeneous positions so that it clips. The 4096-pixel wrap becomes a constant offset folded into the matrix, chosen per batch, and a sign flip makes w positive. The CPU's clip-matrix pass over every vertex goes away.
  - Write the shader in Cg, not GLSL. vitaGL treats `GL_CG_VERTEX_SHADER_EXT` and `GL_CG_FRAGMENT_SHADER_EXT` shaders as Cg and sends every other shader through its GLSL translator (`source/custom_shaders.c` in vitaGL). The `bool` crash was in that translator, and the slot-index fault probably is. Test the 16-slot shader again as Cg.
  - A vertex buffer then depends only on the vertex data, not on the camera.
- **Step b, the cache:**
  - Static buffer objects, one range per program run, with the triangle indices built once. The winding sign is a per-draw culling choice.
  - Key a run by where its data comes from: the EE addresses and lengths of the transfers that feed it (gate G3), with a few sampled words as a quick check.
- **Step c, lazy unpack in the P1 worker:**
  - The emulation thread queues a reference (address, length, sampled words) for a transfer it has seen before with the same words, and the bytes otherwise.
  - The worker decodes UNPACK commands but does not copy yet. When the next program start is a replaced program and every pending source is in the cache, it emits "draw cached range N with these constants". Otherwise it performs the pending unpacks and runs as today.
  - This assumes no later program reads the data a skipped unpack would have left in VU1 memory. Keep it behind a per-game setting and compare pictures with it off.
- **Step d, the background check:** a low-priority thread on core 3 re-hashes the source of every cached range in turn and drops an entry that changed. Write protection through kubridge (C1) is the stricter alternative.
- **Done when:**
  - VIF1 queue bytes per game frame fall from 3 MB to the constants.
  - The per-vertex loop in `DrawWorldBatch` is gone.
  - Pictures match the CPU path within the existing difference test.
  - Free memory (`heap_free_mb` and vitaGL's pools) stays above a floor you set, with least-recently-used eviction.

**W3. Characters the same way.** The skinning program (0x0498, 0x0000 and 0x0050 into 0x01D0) becomes a vertex shader in Cg with the bone matrices as a uniform array, and its vertex data is cached like the world's. Its lighting has not been analysed, so the size of this job is unknown. Done when the pictures match the recompiler's and the program no longer runs on VU1.

- **First step done (23 Nov): the skinning programs run as native code, translated ahead of time.** `tools/vu_aot.py` reads the PC runner's VU1 micro memory disassembly (`--vu1-stats` writes `vu1micro.txt`) and writes C++ for the pairs reachable from given entries: one block per instruction pair, the upper result committed after the lower, delay slots inlined, Play's semantics for CLIP, MAX/MINI, FTOI, DIV and the 32-bit VI registers (`src/common/VuAot.h`). It stops on anything it does not know. `src/common/Re4Skin.gen.cpp` is its output for 0x0000-0x07D0 (entries 0x0000, 0x0050, 0x0498, 0x07C8). `Re4Skin::Run` uses it only while micro memory holds exactly that code (`CVpu::g_nativeProgram`, patch 0105); setting `re4_skin` (on in RE4's profile).
- **Checked:** PC runner `--skin-verify` runs each program in the JIT and natively from the same state and compares VU memory, VF, VI, ACC, Q and clip flags. 300 vblanks of gameplay: 68,269 programs, **no difference**. (The first pass had 192: with a NaN, the x86 JIT's "greater" compare is CMPNLEPS, true for NaN, ARM's VCGT is false; `VuClipGreater` follows each.) Threaded and asynchronous on the PC, the six screenshots are identical to the JIT's.
- **On the Vita:** skinning costs the VU1 worker 70 ms per game frame (it was most of 299 ms) and the worker is idle 85 ms. The game did not get faster (206-218 game frames in 120 s, 219-227 before): the emulation thread then waited 141 ms per game frame on the GS thread, once per frame, in `CGSHandler::Finish`.
- **Then: four vblanks of lead (`gs_frames_ahead`, patch 0106).** The emulation thread could run only 2 vblanks ahead of the GS thread, less than one RE4 game frame (2.3 vblanks), while the GS thread sat idle 89 ms per game frame. Each vblank in flight has a register write buffer; they were 20 MB each (0x140000 entries) and the heap had 2.7 MB free, so they are 8 MB now (most writes in one vblank measured: 118,000 of 524,288; overflows are counted, `gs_wb_peak`, `gs_wb_overflows`). Same build, 120 s: lead 2 213 game frames, lead 4 230 and 234; with RE4's profile 235. Free heap 6-8 MB. The wait on the GS thread fell to 59 ms per game frame.
- **Where that leaves the threads (ms per game frame, ~420):** emulation thread: game code 89, queueing VIF1 data 74, relaying VU1 output 73, waiting for VU1 46, for the GS thread 59. VU1 worker: native skinning 70, unpack 77, other worker work 144, idle 85. So E1 (the relay onto the worker) fits now, and the queue copy is the other large slice.

**W4. Streamed textures by payload hash (all games; G5 in the list).** Record a whole-rectangle transfer as "this region holds the payload with hash H". Write emulated GS memory only when something reads those bytes another way. A texture lookup that matches the region goes straight to the content cache. Today each of about 130 textures per frame is written a nibble at a time (`Source/gs/GsTransferWrite.h`). Done when a steady frame writes no texture bytes into GS memory.

- **23 Nov: the writes themselves made cheaper instead (patch 0108).** PSMT4 blocks through NEON table lookups, PSMCT32 blocks 8 bytes at a time; exact (tests, a Vita self-test, identical PC screenshots). Image data 57 -> 42 ms per game frame on the GS thread; frame rate inside the noise (238-255 game frames per 120 s, 239-268 before). The next GS thread items by size: world 53-60, flush 40-45, read-backs 30-34 (RE4's depth drawn as 16-bit and read as alpha indices, then textures streamed into the same buffer: needs dirty areas by block; see PERF_WORK_NOT_DONE.md, "The GS thread after W3").
- **Then (23 Nov): read-backs and uploads a GS block at a time, and world draws merged** (consecutive retained batches with the same uniforms as one draw, from shared buffers made once a frame). Same build A/B: 263/265 against 255/258 game frames per 120 s; the emulation thread's wait on the GS thread 15-21 ms per game frame against 53-60. The GS thread has stopped being the main limit: the emulation thread (game code 88, VIF1 queueing ~70, relay ~76, VU1 wait ~40) and the VU1 worker (JIT programs ~157 ms besides skinning) are.

**W5. One queue record per batch, and no relay (all games).**

- **Why:** every hand-off to the GPU thread is a `std::function`, a mutex and a `notify_all` (`Source/MailBox.cpp`). The world path alone makes 1,800 to 3,600 per game frame, and each is first relayed through the emulation thread (E1 below).
- **How:** the VU1 worker collects its batches and submits them in blocks, straight to the GPU thread's queue. The GPU thread spins briefly before it sleeps.
- **Done when:** mailbox calls per game frame fall by a factor of ten or more, and the emulation thread's relay time is gone (E1).

**W6. The cost of a draw.**

- **Why:** a draw through vitaGL costs about 20 µs today by my arithmetic: 97 ms a second over roughly 4,500 draws, where the draw count is my estimate. At 30 fps, 1,800 runs drawn one by one would take 36 ms, more than the whole budget.
- **How, in order:**
  1. Merge consecutive runs whose constants are bit-identical into one draw.
  2. Measure again with W2's static buffers, which remove vitaGL's vertex copy.
  3. If a draw is still above 10 µs, add a fast path to a fork of vitaGL: bind a compiled program, the vertex streams and a uniform block, then `sceGxmDraw`, with none of its per-draw state checks. G9 in the list already suggests building vitaGL from source.
- **Done when:** gate G4 replays the frame at 40 a second or more.

**W7. The generic path for what is left (all games; G2 in the list).** After W2 and W3 only the HUD, effects and particles go through the register path. Recognise the common packed register lists and convert a whole run in one loop. Do this last, and only if G0 still shows it.

### VU1 thread: to 25 ms

- **V-a. No unpack for cached geometry.** This is W2 step c.
- **V-b. No skinning on VU1.** This is W3. At the measured cost per VU cycle, skinning alone needs more than three cores at full speed (my estimate, assuming it costs what the world loop did).
- **V-c. The remaining 13% of VU1 cycles.** At today's cost they still need two to three cores at full speed (same estimate). Either replace the next two programs (0x07C8 and 0x3008) the same way, or build the new recompiler (V2 in the list). The doc's own allocator experiments show the existing recompiler cannot be pushed further. V2 is the choice that helps all games.
- **V-d. Parse VU1's own GIF output on this thread.** See E1.

### Emulation thread: to 28 ms

**E1. Stop relaying VU1's output (all games).**

- **Why:** with asynchronous VIF1 the worker's output still returns to the emulation thread. `CVpu::FlushPendingXgKicks` (`Source/ee/Vpu.cpp`, patch 0097) parses every XGKICK and VIF1 DIRECT packet there and submits every world batch there. `CVpu::QueueVifData` also takes a mutex and copies the bytes for each of about 6,900 transfers per game frame.
- **How:**
  - The worker parses its own PATH1 and PATH2 packets and submits to the GS queue directly.
  - Order is already protected by an existing rule: a GIF transfer (PATH3) waits until the worker is quiet. Add one rule: the emulation thread flushes its GS write buffer before it queues VIF1 data.
  - SIGNAL and the case of another path in the middle of a packet keep today's logic, with the roles swapped: the worker waits and the emulation thread wakes it.
  - Measure first. The emulation profiler's sections show how large the relay is; do this only if it is a large slice.
- **Done when:** the emulation thread spends no time in `FlushPendingXgKicks`.
- **Measured first (17 Nov), and not done as written.** The VU1 worker never set its own profiler section, so its unpack and program time showed as the emulation thread's (`ps2_VIF`, `ps2_VIFunpack`, `ps2_VU1`): the "half of the thread relays VU1 and VIF1 output" figure came from that. Patch 0103 gives the worker its own section (perf.csv `vu1_sections`, EmuProfile order) and splits the relay (`ps2_VU1relay`) and the queue copy (`ps2_VIFqueue`) out. RE4 gameplay, 120 s, ms per game frame:

  | | Before 0104 | With 0104 |
  |---|---|---|
  | Game fps | 2.29 | 2.28 |
  | EE: queueing VIF1 data | 100 | 66 |
  | EE: relaying VU1 output | 53 | 64 |
  | EE: waiting for VU1 | 32 | 97 |
  | EE: waiting for the GS thread | 110 | 59 |
  | EE: game code | 81 | 85 |
  | VU1 worker: programs / unpack / idle | 229 / 51 / 140 | 299 / 63 / 57 |

  Patch 0104 signals the worker's semaphore only when it is about to sleep (it was a system call per queued VIF1 packet). The emulation thread saves 34 ms of queueing per game frame and spends it waiting: it is not the limit. The worker is: with `vu1_stats=1`, the skinning programs (0x0498, 0x0000, 0x0050) are 91% of VU1's cycles (the world program runs as HLE). Moving the relay onto that thread, as E1 says, would add 64 ms to a thread with about 57 ms idle. **Next is W3 (skinning off VU1)**; E1 comes back once the worker has room, or the relay goes to the GS thread with W5.
- **Tried after W3 (23 Nov), and not kept.** With native skinning the worker had room, so it decoded each XGKICK packet into GS register writes (`CGIF::DecodePath1Packet`, the same expressions as `ProcessPacked`/`ProcessRegList`; SIGNAL/FINISH/LABEL, transfer registers, HWREG and IMAGE left to the raw parse) and the emulation thread only appended them. Exact: on the PC 70,930 packets decoded, all 70,930 identical to the raw parse's writes, screenshots identical. But on the Vita (same build, 120 s): 228 game frames with it, 242 without. The emulation thread's relay did not shrink (62 -> 63 ms per game frame) and decoding cost the worker 59 ms (a vector of 16-byte writes per packet), so the emulation thread waited on VU1 89 ms instead of 35. The patch is kept out of the series.
- **What the relay is (patch 0107, sections `relayDirect` and `relayWorld`):** per game frame about 50 ms: VIF1 DIRECT data 21, PATH1 packets 19, RE4 world batches 10. No part is large enough to move on its own. (24 Nov, patch 0120: a faster GIF PACKED loop and one GS call per world batch bring it to ~37 ms: DIRECT 15, PATH1 15, world 7; see PERF_WORK_NOT_DONE.md.) Run to run, the same build gives 239-268 game frames in 120 s (about +-5%), so a change needs several runs.
- **The emulation thread now (ms per game frame, ~410):** game code 83, waiting for the GS thread 78, queueing VIF1 data 53, the relay 50, waiting for VU1 24. Queueing (a mutex and a copy per DMA transfer, `CVpu::QueueVifData`) is the largest overhead left there, but while the thread waits 78 ms on the GS thread, the GS thread is the limit again.

**E2. The IOP: shrink it where it is.** The IOP thread on core 3 lost 12% in gameplay (measured 16 Nov, commit `20875f2`), so that is not the way. Its cost at full speed is about 12–15 ms per game frame (my estimate from the movie figures). The remedy is R3 in the list: native replacements for the game's own copies of SIO2MAN and PADMAN (16% of IOP time) and libsd (7%), and Capcom's sound mixer (37%). Those shares were measured in the intro movie; take the IOP profile in gameplay before starting.

**E3. Native overlays for the game's hottest functions.** This is the step that can close the EE's gap, and it is new for this project.

- **What:** a table keyed by game serial, function address and a hash of the function's code. Each entry is a native C++ function that does what the game function does, on emulated memory.
- **Why it can work here:**
  - RE4 keeps its symbol table in memory (5,602 names, `docs/RE4.md`), so the profile reads as function names.
  - The project already replaces game code this way for movies: `src/common/MpegHle.cpp` patches a stub that makes an HLE syscall (`CPS2OS::SetHleHooks`, patch 0060).
  - Writing a native equivalent from a disassembly is work an AI session does quickly. What it cannot do unaided is prove the result right, which the harness below does.
- **Two ways in:**
  - For large functions called up to a few thousand times a frame, the existing syscall stub. Patch 0060 reserves 16 numbers and most are taken, so use one number and find the overlay by the caller's address.
  - For small hot leaf functions, a check where a block is compiled: a block that starts at an overlay's address compiles to one native call and a return. A syscall per call would cost more than these functions do.
- **The harness (PC runner), which makes this safe:**
  - At an overlay's entry, save the registers and write-protect EE memory.
  - Run the recompiled original, and record the pages it wrote and the registers it left.
  - Restore, run the overlay, and compare pages and registers. Report the first difference with the inputs that caused it.
  - Copying and comparing all 32 MB on sampled calls is the simpler form if page protection is awkward under WSL.
  - Run it over a recorded gameplay session for every overlay before it is switched on.
- **Order of work:** by G2's ranking, top first, until the emulation thread meets its budget. Sony library functions that show up (`sceVu0*` matrix code, memory copies) are keyed by code hash alone and serve every game: that is C3 in the list.
- **Done when:** the game code share of the emulation thread is under 20 ms per game frame, and the harness reports no differences.

**E4. The rest of the EE profile (all games).** C2 (COP2 flag work only where flags are read) if G2 shows time in VU0 code. Then tier 2's remaining gaps. The on-device optimizing compile (B1) only if overlays and these leave a gap.

**E5. R2, if the profile says the draw phase can be separated.** Running the game's draw phase on every second tick halves that part of the EE's work and all of the VU1 and GPU work for the skipped frames. Gate G5 tests it on the PC first.

## Order, and what can run side by side

1. **Gates G0 to G3.** One day.
2. **W1 and W5, and the merge step of W6.** Days. They are contained, and they give the first visible gain.
3. **W2**, then gate **G4.** One to two weeks.
4. **W3 and W4.**
5. **W6's fast path** if G4 asks for it, then **W7**.

The EE work does not touch the renderer. A second session in its own worktree, as the movie and gameplay sessions were run before, can start **E3's harness** right after G2 and work down the ranking while the renderer work proceeds. **E1** belongs to whoever owns patch 0097. **E2** and **V-c** can wait until G0 shows them at the top of their thread.

## If a true 30 is out of reach: 30 on screen

Retained geometry makes in-between frames cheap. A frame between two game frames is the same cached buffers drawn again with interpolated matrices. It costs GPU thread time only, and no EE or VU1 work.

- **If the EE manages 30 updates a second but not 30 draw phases** (R2 works): draw 15 game frames and 15 in-between frames. The screen shows 30 and the game runs at the right speed.
- **If the EE cannot manage 30 updates a second:** the game runs slow whatever the screen shows. Nothing in this plan fixes that except more of E3.

## What is proven and what is not

| Claim | State |
|---|---|
| The renderer's measured parts and their sizes | Measured by the sessions on the Vita |
| The emulation thread is 150–250 ms per game frame | My estimate. G0 measures it |
| RE4's EE time is concentrated enough for overlays | Unknown. G2 measures it |
| World vertex data arrives from the same addresses each frame | Unknown. G3 measures it. The game cannot copy 3 MB a frame at 30 fps on a real PS2, so referenced static data is likely |
| Skipped unpacks are never read by a later program | An assumption, behind a setting, checked by comparing pictures |
| Shaders in Cg avoid the translator faults | vitaGL's source shows Cg shaders skip the translator. That this cures the slot index is untested |
| The GPU and draw path manage the frame at 30 | Unknown. G4 measures it |
| The game's draw phase can be skipped on odd ticks | Unknown. G5 tests it |
| The skinning program fits a vertex shader | Likely, not analysed |

## Working rules for this stretch

- **Count game frames against the three thread budgets**, in one table at the top of [PERF_WORK_NOT_DONE.md](PERF_WORK_NOT_DONE.md), updated with every result.
- **Build the replay benchmark early (T4).** Runs of 120 s that spread from 1.5 to 2.1 fps cannot resolve a gain under 15%. A recorded frame replayed on the Vita can, in seconds.
- **Hardware counters need no kernel code.** The SDK has `psp2/perf.h`: `scePerfArmPmonSelectEvent`, `scePerfArmPmonStart` and `scePerfArmPmonGetCounterValue` per thread, with cycle, cache-miss and stall events. Whether retail firmware lets a homebrew app use it is untested; one call and its return value answers that.
- **Every shortcut that assumes something about the game sits behind a profile setting** and has a comparison run with it off.
- **Park these:** more G1 work through vitaGL (measured as no gain), G4 (0.2% for RE4), more core 3 tuning, the IOP thread in gameplay (measured −12%), more work on the existing VU register allocator, and B6's 500 MHz test.

---

## Review of the first two days of results (16 November)

This is the evidence behind the plan above. I read `docs/PERF_WORK_NOT_DONE.md` at `76024cb` and the code behind its numbers. The work took RE4 gameplay from about 0.7 to 1.5–2.1 game frames a second. The measurements also show that my estimates for several renderer items were too high, so the 8–15 frames a second I projected will not come from the remaining items as written.

### What landed, against what I expected

| Item | What I expected | Measured on the Vita |
|---|---|---|
| P1 asynchronous VU1 | The largest general gain | 0.6–0.8 → 1.0–1.4 game fps |
| V1 world on the GPU, first half | Large for RE4 | 1.0–1.3 → 1.6–2.0 game fps |
| R1 depth-blur skip | A large share of the post-processing cost | Small: 115 → 130 game frames per run. Two target uploads, two read-backs and two new targets per frame remain |
| G1 own shaders and vertex ring | A clear gain | None: vitaGL's fixed-function path was not the cost |
| G4 palette textures | Useful | Measured before building: 0.2% for RE4. Dropping it was right |
| P3 fourth core | Useful for the light threads | Within noise in gameplay, where one thread is the wall |
| V2 steps in the existing recompiler | Small; the new recompiler is what matters | 29% fewer instructions in the world loop, which RE4's profile no longer runs on VU1. No Vita figure |

### What the numbers say

1. **The GPU thread needs about 16 times less time per game frame.** It spends 948 ms of every second in the pump at about 1.8 game fps. That is about 530 ms per game frame, against 33 ms at 30 fps.
2. **The measured parts cannot get there.** They add up to 414 ms a second. With all of them at zero the thread would be 1.8 times faster. The other 534 ms a second is in no timer.
3. **`gpu_pump_ms` is elapsed time, not CPU time** (`CGSH_Hardware::Pump`, `src/gs/hw/GSH_Hardware.cpp:282`). The doc calls the thread "busy about 95% of the time"; the `threads` column says whether that is work or waiting.
4. **The round trips are one mechanism, not five parts.** Target uploads, read-backs, new targets and relayouts all come from the game reusing a buffer under another width or format.
5. **The emulation and VU1 threads have no figures in the doc.**

Where the unattributed half probably goes. This is from reading the code and the docs' counts; the sizes are my estimates and need timers to confirm.

| Suspect | Why | Rough size |
|---|---|---|
| The world path outside its draw call | The Vita default is one GPU draw per program run. Each vertex is copied into the batch, transformed by the clip matrix on the CPU to find about 150 triangles that need clipping, converted from 12 integers to 13 floats, then copied again by vitaGL. Each run also costs two heap blocks and one or two mailbox calls | 150–220 ms/s |
| Textures the game streams every frame | About 130 small textures per frame are still written into emulated GS memory a nibble at a time before the content cache hits | 45–90 ms/s |
| Everything else | Register processing for characters, effects and the HUD, and the mailbox | The rest |

Timers around the world vertex loop (`DrawWorldBatch`), the transfer write (`FeedImageDataImpl`), `WriteRegisterMassively` and the mailbox receive would settle it.

### Points to fix in PERF_WORK_NOT_DONE.md

- **`gpu_world_slots=1` is described as "the same speed".** The run totals next to it say 207 game frames before and 147–153 after, which suggests the one-batch-per-draw fix cost about a quarter of the speed. State both, or rerun the pair warm. Every draw also uploads all 16 slots (112 vectors) to use one.
- **"C2 needs the EE profile, which the PC runner cannot give."** The Vita's `ee_hot_after` gives it (gate G2).
- **"T2 and T3 are Vita-only" understates how close they are.**
  - T2 has an SDK interface (`psp2/perf.h`, above).
  - For T3, the app's kernel module can add CapUnlocker's third hook, the one it did not copy. That hook unlocks the thread suspend and context calls for apps (`sceKernelSuspendThreadForVM`, `sceKernelGetThreadContextForVM`).
  - The alternative is to sample inside the kernel module with `ksceKernelGetThreadCpuRegisters`. Both are untested.
- **Two V2 steps are marked "untested on ARM hardware" but are on by default,** and the T1 row says the CI logs were not checked. The Vita runs since then exercise them in RE4 only. Run VuTest on the Vita, or confirm the ARM job in CI is green.
- **The "IOP thread on core 3" row had no result at `76024cb`.** Commit `20875f2` filled it in.

### What I checked

- **Read in the repository:**
  - `docs/PERF_WORK_NOT_DONE.md` (to `20875f2`), `docs/RE4_GAMEPLAY.md` and the changes to `docs/RE4.md`.
  - `src/gs/hw/GSH_Hardware.cpp` (pump, targets, transfers, state, world path), `src/gs/Re4Vu1Hle.cpp`, `src/common/Re4Vu1Batch.h`, `src/common/MpegHle.cpp` (how it hooks game code), `src/vita/core3/core3.c`, `src/vita/Cores.h` and the main loop in `src/vita/main_vita.cpp`.
  - The Play tree with patches applied through 0100 except the CodeGen patch 0098: `Source/ee/Vpu.cpp`, `Source/ee/Vif1.cpp`, `Source/MailBox.cpp`, `Source/gs/GsTransferWrite.h`, and patch 0060.
- **Read outside it:**
  - vitaGL's source: `source/custom_shaders.c`, `source/framebuffers.c` and `source/vitaGL.h`.
  - The Vita SDK headers: `psp2/perf.h`, `psp2kern/kernel/threadmgr/debugger.h` and the function database.
  - CapUnlocker's `main.c`, which uses the same 0x114C offset as the new kernel module.
- **Not done:** nothing was run on a Vita and nothing was built. I could not see CI results from this session.

## 5 Dec 2026: the emulation thread's VIF1 hand-off, measured again (GXM, RE4 gameplay)

The emulation thread is 98% busy. VU1 is at 64-77% and the GPU thread at 67-80%. Shares of the emulation
thread:
- EE 46%.
- VIF1 hand-off about 29%: copying data into the ring 11.4%, queueing 5.4%, relaying DIRECT packets 4%,
  relaying world batches 3.3%, waiting for VU1 to go quiet 3.4%, relaying XGKICKs 1.1%.
- IOP about 11%: code 5.9%, kernel and HLE calls 3.6%, I/O 1.8%.

Tried (patch 0156, all off):
- **vif_source_prefetch:** prefetching the copy's source moves the time from the copy to the queue.
  No gain.
- **vif_zero_copy:** the worker reads VIF1 DMA data in EE RAM, with no copy. The copy goes from 11.4%
  to 1.5%, but the emulation thread then waits for VU1 (3.6% -> 12.6%) and fps stays the same.
  Not exact: on the PC with --mtvu, 2 runs in 3 differ at shot 3. RE4 rewrites DMA data before the
  worker has read it.
- **The VU1 quiet waits are all one register:** reads of VIF1_STAT. About 2 per game frame on the PC,
  values 0 or 0x80 (DBF only). RE4 reads which VU1 double buffer is current; it does not poll.
- **vif_stat_nowait** (measurement only, not exact): the status read does not wait. Alone: 4.98/5.11
  fps against 5.15. With zero copy: 5.34/5.38 (+4%).

Conclusion: freeing ~16% of the emulation thread gives ~4% fps. The time moves to the VU1 and GPU
threads, which run at 77-80%, and the cores share memory bandwidth. A safe version needs DBF predicted
on the EE side and DMA ends held until the worker has read the data; for ~4% that is not worth it now.

IOP in gameplay (iophot, 70 s): 0x200 is 11.9% of IOP samples. The rest is spread over the game's own
modules (0x72000-0x78000, 0x8A000-0x8D000). libsd and intrman are already HLE (~185k libsd and ~130k
CpuSuspendIntr/CpuResumeIntr calls in the profile). Native replacements would mean the game's own sound
driver (RE4-specific). Given the hand-off result above, expect about a quarter of the thread time saved
to show up as fps.

### Later on 5 Dec: the safe versions (patch 0157), and the whole-system bottleneck map

**`vif_dbf_predict`** (0 off, 1 predict, 2 verify). The EE thread follows the VIF1 commands as it
queues them: byte counts of UNPACK (as Play reads them: WL/CL, V4-5, 4-byte alignment), MPG,
DIRECT, STMASK/STROW/STCOL, the DBF bit (OFFSET clears it, MSCAL/MSCALF/MSCNT flip it), and stops
trusting itself at an interrupt bit, MARK, or an unknown command. It is reset from VIF1's real state
at every quiet wait. A VIF1_STAT read then answers without waiting for the worker.
- PC (`--mtvu`, verify mode): 0 mismatches; screenshots identical to off.
- Vita: 184 reads predicted per 100 s, quiet waits 9.3 -> 0 ms per game frame, but fps 5.00/5.07
  against 5.05/5.02 off. The wait moves to the next sync point (VU1sync +4 ms, VIF +3 ms).
  **Off.**

**`vif_zero_copy` made safe.** Data goes by reference only after a clean scan (no interrupt bit
before it) and not in MFIFO mode. Channel 1's end waits until the worker has taken every record
queued by reference. When the EE can see the end (the channel's D_STAT interrupt mask or its D_PCR
bit), the wait happens at the end itself. Otherwise the end is held and released at the next tick or
at any CHCR, D_STAT or D_PCR access, so no emulated time passes.
- PC: exact. The one alternative shot (shot 7, d3d7ee93) also appears in 1 of 3 off runs under
  load. A first version that let emulated time pass while the end was held was not exact.
- Vita: **4.92 -> 3.34 fps.** RE4 has the VIF1 DMA-end interrupt enabled, so every chain end waits
  for the worker to finish the whole chain: VU1quiet goes 8 -> 125 ms per game frame. The copy is
  cheaper than waiting. **Off.**

**Where a game frame goes** (Vita, GXM, RE4 gameplay, dp2off: 5.14 fps, ~195 ms; ms per game frame):

| Thread (busy) | Work |
|---|---|
| Emulation (99%) | EE code 87; VIF1 hand-off 59 (copy 22, queue 11, relay DIRECT 8, relay world 7, VU1 quiet 9, XGKICK relay 2); IOP 23 (code 11, kernel/HLE 7, I/O 4, counters 1); DMA I/O 5; ticks 4; VIF 4; other 4 |
| VU1 worker (72%) | VU1 native code 73, RE4 world HLE 41, UNPACK 19, DIRECT 17, VIF commands 11, VU1 8; idle 27 |
| GPU (76%) | idle 40; image writes into GS memory 12, retained world 10, read-backs 9, registers 8, world draws 8, skinning 6, world vertices 6, flush 5, CPU clipping 5, texture hashing 5, textures 5 |
| SPU2 (16%) | mixing |

How the threads interact: the emulation thread waits on the worker 10-14 ms per frame (quiet,
sync, VIF), and the worker waits on the emulation thread for its 27 idle ms. Every cut on the
emulation thread so far showed up as ~1/4 or less in fps, or as a wait at the next sync point. To
reach 10 fps (100 ms), each of the three big threads must lose about half its work, not just one.

Ranked by size, then by the odds of a gain, given the above:
1. **EE code, 87 ms.** The profile is flat (top block 3.2%). Only the JIT itself can move it (block
   linking, calls, register caching): large work, uncertain.
2. **VU1 worker, 165 ms busy: native VU1 73 + HLE 41.** It becomes the limit as soon as the
   emulation thread speeds up. Native VU1 code quality (or more RE4 programs on HLE, which is
   game-specific) is the lever.
3. **VIF1 hand-off, 59 ms.** Mostly explored now: zero copy (needs the end wait), batched publish,
   ring sizes, prefetch, status prediction all gave nothing. Left: relays (17 ms) moving off the
   emulation thread, which needs the GIF path order owned by another thread. Medium odds, ~1/4 of
   the gain.
4. **IOP, 23 ms.** The game's own sound driver (RE4-specific); the IOP thread lost 12% in gameplay.
5. **GPU thread:** 40 ms idle; not the limit until the other two lose ~40 ms.

### Research, 5 Dec (late): general levers for RE4

**Emulated pacing (`vu1_idle_wait`, patch 0158, off).** On the Vita, RE4 took 2.98 vblanks per game
frame (t > 13 s). A PC run over about the same play (the Vita's wall-clock button script converted to
vblanks) took 2.16, with and without threaded VU1. Idea: the EE idles in emulated time while the
VU1 worker is late, so per-vblank costs (IOP, timers, SPU2 mixing) repeat. Test: the EE, when idle
with VU1 work queued, waits for the worker in real time. PC: same frames and screenshots as
without. Vita: vblanks per game frame 2.95 against 2.95, fps 3.64/3.58 against 3.84/5.11 (99 ms
of waiting per game frame). Emulated time is not stretched by the worker. The PC/Vita difference is
the content (the Vita script runs on wall-clock time). **Off.**

**The Vita is memory-bandwidth bound.** `copy_bench`: memcpy of 1.1 MB on an idle Vita 310 MB/s
(two threads 361). In gameplay the VIF1 ring copy runs at about 210 MB/s (4.2 MB in 21 ms per game
frame). This explains the results so far:
- EeRec ran ~40% fewer ARM instructions and gained 0-1%.
- Every cut on one thread shows up as ~1/4 or less, as the cores share the memory bus.
- Zero copy saves the copy but needs the end-of-DMA wait.

Bytes per game frame that cross the bus several times: VIF1 data 4.2 MB (the game writes it, the
ring copy reads and writes it, the worker reads it; DIRECT data, about 1.7 MB, is then copied into
kicks, parsed by the relay into the GS write buffer and read by the GS thread), GS image writes
1.6 MB, read-backs 0.23 Mpix, uploads 0.13 Mpix. The VIF1 path alone is about 20-25 MB of traffic
per game frame, against roughly 600-700 MB/s of copy traffic the bus gives.

**From other emulators** (AetherSX2/ARMSX2 user guides; no technical docs exist): their levers are
fastmem, MTVU, EE underclock (cycle rate 75%), and "disable read-backs". The last two change game
behaviour (not exact). They run on 2-3 GHz cores with far more memory bandwidth.

**What follows for general work:** count bytes moved, not instructions. Candidates by size:
1. DIRECT data's path (about 1.7 MB a frame, touched 5-6 times): the relay could hand GS-ready
   register lists through without the kick copy and the write buffer copy (one parse, no copies).
2. The VIF1 ring copy (4.2 MB, read and write): only zero copy removes it, and RE4's end-of-DMA
   interrupt makes the safe version wait. Unless the worker keeps up (it does not), no way round.
3. Measure first: the Cortex-A9 performance counters (cache misses, stall cycles per section)
   need user-mode access, which only kernel code can grant (PMUSERENR). The app's own kernel
   module (core3) could do it.

### 5 Dec (night): performance counters, and DIRECT data kept in the VIF1 ring (patch 0159)

**Performance counters: no way in.** A kernel module (now removed) set PMUSERENR on every core, and
pmu.txt read 1 on all four. User threads still read 0, so the kernel resets it per thread on a
switch. `scePerfArmPmon*` (ScePerf) crashed the app: the main thread stopped in a system library
(0x30004), so retail apps cannot use it. All counter code is reverted. Cache-miss counts per section
are out of reach without a kernel hook on every thread switch.

**`direct_ring_ref` (patch 0159, off; host `--direct-ring-ref`).** Threaded VU1 only. A DIRECT
packet that the worker reads in place from the VIF1 ring is no longer copied out of it:
- The kick points into the ring, and the GS thread takes its image data from there by reference
  (`CGSHandler::g_imageDataHold`). In RE4 that is 316 of the 348 MB of DIRECT data.
- A hold table in ring order (`RING_HOLDS`) keeps each part. The worker adds a hold, the kick's and
  the GS thread's references release it, and the EE thread's ring writer treats the oldest live
  hold as the read position.
- When the writer finds the ring full and the oldest hold's kick is not relayed yet (only this
  thread relays), it copies the data of the waiting kicks out of the ring (`DetachRingKicks`) and
  waits normally.
- If only the GS thread's references are in the way, it waits up to 100 ms instead of 2.

Results:
- **Vita, RE4 gameplay, pair 2 (pair 1's off run is the usual first-run outlier):**
  - fps went from 5.05 to 5.15 and from 4.97 to 5.10 (+2 to 2.6%).
  - Worker VIFdirect fell from 17.5 to 8.3 ms per game frame, and the worker is idle 6 ms more.
  - On the emulation thread, VU1quiet fell from 9.2 to 4.0 ms; the new VIFlock wait is 2.7 ms.
  - 0 overflows in 65 s; about 160,000 kicks were copied out of the ring for room.
- **PC with `--mtvu`, normal ring:** exact (shots match off, 0 overflows) in all runs of the final
  version.

First versions, worse:
- Going to the overflow queue whenever a hold blocked cost 5.6 ms of VIFqueue: +1% only.
- Copying when the ring was over 3/4 full: 5.10 to 4.97 fps.
- The EE relaying kicks itself from the writer's wait: not exact.

**Found on the way: the VIF1 overflow queue is not exact.** With direct_ring_ref off and a test flag
that sends a full ring straight to the overflow queue (`--vif-overflow-at-once`, host only), a
256 KB ring under load changes shots 0, 5 or 10 in about half the runs. Without the flag the same
runs are exact in 8 of 8.

The overflow queue lets the EE run ahead of the worker by more than a ring. Normal RE4 runs never
use it (0 stalls, every full ring is waited out), so off is not affected today. A possible
worker-side ordering race (ring records published just before the switch to the overflow queue)
is closed now, but that was not the cause; the cause is still unknown.

direct_ring_ref still reaches the overflow queue in one case. A GIF DMA resumed inside a relay
writes to the ring while the kick being relayed holds it, and that kick's data cannot be moved. Only
the 256 KB stress ring hit it (about 120 times a run, 2 runs of 6 not exact). The 4 MB ring never
did on the PC or the Vita. Hence off until that case or the overflow queue is fixed.

**Update, 5 Dec:** direct_ring_ref is **on by default** (the measured +2 to 2.6%). `direct_ring_ref=0` (Vita) or `--no-direct-ring-ref` (host) turns it off. The overflow queue fix stays open.

### 5 Dec (night, later): the next lever, looked for and tried

Where the emulation thread goes now (the limit; Vita RE4 with direct_ring_ref on, ms per game frame):
- EE 86, VIFcopy 21, IOP 11 (+ kernel 7, io 3), VIFqueue 11, relayDirect 9, relayWorld 7, EEioDma 5.
- The VU1 worker is idle 31 ms and the GPU thread 41 ms.

Fresh hot spots (`hot1`, 70 s of gameplay):
- **EE samples** are flat. The interrupt path is the only general block: the BIOS dispatch at
  0x1FC0xxxx is 2.4% and libtimer's TIMER1 handler 2.1-2.8%, about 4-5 ms a game frame together.
  Syscalls are ~150 a second each at most (WaitSema, SleepThread, iWakeupThread).
- **IOP:** 11% of samples land in the 0x200-0x21F bucket. It holds the BIOS's thread finish,
  return-from-exception and idle stubs, so most of it is likely the IOP idle, not a cost.

Since EeRec's 40% fewer instructions gained 0-1%, the EE is memory bound and shares the bus with
the other threads. So the levers are bytes moved. Tried:
- **Smaller VIF1 ring, to fit the caches (no code change):**
  - 1 MB: 5.13 to 4.49 fps; 512 KB: 5.07 to 3.84.
  - The ring overflows (VIFqueue 33-59 ms), as on 26 Nov.
  - On the PC, these rings also hit direct_ring_ref's in-a-relay overflows (~150 a run; 1 of 3
    runs not exact at 512 KB).
  - **4 MB stays.**
- **`relay_prefetch`** (the DIRECT packet's lines prefetched before the relay's GIF parse; the data
  is cold in the ring): 5.15 to 5.12 fps, relayDirect 9.3 to 10.2. **Removed.**
- Safe zero copy was not retried: it lost ~32% (4.92 to 3.34 fps) to the end-of-DMA wait, which is
  structural.

What is left that is general, by size:
- The EE JIT as a whole (86 ms, memory bound: a large rework, each step below the noise).
- The VIF1 ring copy (21 ms: only zero copy removes it, and RE4's DMA-end interrupt forces the wait).
- The interrupt path (4-5 ms: native BIOS dispatch and a native libtimer handler, the latter by
  code signature since it is SDK code in each game).
- IOP 21 ms (game sound driver code, spread out).

### 5 Dec (night, last): on-Vita compiling, and RAM placement

Can the EE code be compiled on the Vita before the game starts? In effect it already is:
- The persistent JIT cache (patches 0064/0065) saves compiled blocks and loads them at boot.
- Tier 2 (`tier2=1`) and EeRec (`eerec=1`) are on-Vita optimizing compilers with their own caches.
- Neither helps RE4, because the EE is memory bound (EeRec: 40% fewer ARM instructions, 0-1%).

Measured tonight (Vita RE4 gameplay, current build, direct_ring_ref on):
- **Tier 2 in gameplay** (`tier2=1`, second pass so the caches are warm): 5.02 to 4.73 fps.
  EE time is unchanged (86.0 vs 85.8 ms a game frame), and the emulation thread gains 5 ms of
  idle. The cold first pass is 3.98 to 2.67. No loading hang in either pass (the read-ahead
  polling fix held). **Stays off.**
- **PS2 RAM placement** (host hooks for the EE and GS RAM allocations, `ram_phycont`):
  - GS RAM in a PHYCONT memblock: 5.23 to 5.08.
  - EE RAM in PHYCONT: the 32 MB allocation fails (0x80024302).
  - EE RAM in a plain USER_RW memblock: 5.11 to 5.17 average, inside the noise; EE time unchanged.
  - **Removed** (the hooks are not kept).

So nothing on the EE compile side moves RE4, wherever it runs. The levers left are the ones in the
list above: bytes moved (the VIF1 ring copy), the interrupt path, and the IOP.

### 6 Dec (early): the interrupt path, the IOP, and VIF1 zero copy again

**Native EE interrupt dispatch (`native_int`, patch 0160, off).** Play's BIOS code at 0x1FC00200
(INTC/DMAC handler lists) now runs in C++: only the game's handlers and the alarm handler run as
EE code, each returning to a stub (`syscall 0x668`) that resumes the scan; the exit does what
`SYSCALL_CUSTOM_EXITINTERRUPT` does. Same register and stack state for the handlers (sp, gp, a0,
a1, EPC saved at the BIOS frame + 0x220). RE4: ~48k interrupts per 600 vblanks, about one handler
each.
- PC: screenshots identical with and without (two runs each).
- Vita, three pairs: 5.03 to 5.15, 5.13 to 5.11, 5.18 to 5.19 fps. EE time falls 1-3 ms a game
  frame each time, but VU1quiet rises by about as much. **Off** (in the noise).
- Not in save states: a state saved inside a handler with it on would not resume the scan.

**IOP (21 ms):** nothing clear left. The interrupt entry/exit is already lean C++; IOPkernel is
the sound driver's own HLE calls (~250k libsd calls, ~125k each of the intrman suspend/resume
calls per 70 s); fewer SPU2 interrupts made it poll more (26-28 Nov). The 11% of IOP samples at
0x200-0x21F are the idle stub (idle time is already skipped).

**VIF1 zero copy, its ceiling (patch 0161 test tools):**
- Host `--vif-ref-check`: copied records also keep their EE RAM source, and the worker compares
  the two when it takes a record. RE4: 0 of 1.75M records changed before the worker took them;
  0 also with the worker slowed until the ring stays full (`--vif-worker-spin-us 5/20`, up to
  10,600 records queued). RE4 never writes over VIF1 data the worker has yet to read.
- Zero copy without the DMA-end hold (`vif_zero_copy=1 vif_ref_hold=0`, new Vita setting; measure
  only, unsafe in general): PC screenshots identical. Vita: VIFcopy 21 ms goes, but VU1quiet goes
  2.8 to 21 ms and the worker's idle 30 to 23 (VIFdirect 8 to 18: ring refs do not cover EE RAM
  data). 5.10 to 5.15 fps.
- So a safe version (an EE store check on pages the worker still reads) is not worth building now.

**What this shows:** the emulation thread and the VU1 worker are now balanced. Work taken off the
emulation thread alone turns into waiting for VU1 (`VU1quiet`). The next gains need the worker
cut too (VU1native 73, VU1hle 41, VIFunpack 18, VIFcmd 10, VIFdirect 8 ms a game frame), or both
at once (zero copy plus ring refs for EE RAM data, and native_int).

## 6 Dec 2026: VU1 programs on their own thread (vu_split, off: slower)

**What it is (patch 0162, general):** `vu_split=1` (host `--vu-split`). VU1 programs started by
VIF1 run on a second thread (`VU1 programs`, core 3 by default, `vu_split_core`). The worker goes
on with the VIF1 data after MSCAL.
- UNPACKs go to a staging copy of VU memory, with the lanes written recorded per qword.
- The copy is committed once the program has ended, before the next one starts. The program sees
  VU memory as without the split.
- MSCAL/FLUSH/MPG wait for the program, as do DIRECT, MSKPATH3 and PATH3 records (kept after the
  program's kicks).
- A program past 100 slices gets the staged data at once (it may spin on VIF1 data).
- The idle checks include the running program and the open stage.

**Exactness:** PC screenshots match the baseline; one run was one game frame ahead at the end,
which is timing (a split-off run varies in the same way at shot 420).
- First bug found: VIF1 looked at a program that ended just then and stalled for good. It now
  goes on when the program it waits for has ended.

**Vita, RE4 gameplay (2nd passes):**

| Waits | Off | On |
|---|---|---|
| With yields | 5.23 | 4.32 fps |
| Pure spins (`vu_split_yield=0`, default) | 5.11 | 4.37 fps |

- The PC counts show why: 1,722 programs per game frame, and in 317k of 418k hand-offs VIF1 soon
  reaches a command that waits for the program.
- RE4's VIF1 stream is serial: the next batch's data (about 120 qwords) is small next to the
  program. Overlap is little; the cost of each hand-off between cores is not.
- Worker: VU1quiet 158 ms (waiting for the program). VIFunpack 18 to 28 ms (staging, VU memory
  moving between cores).
- Emulation thread: VU1quiet 4 to 35 ms, VIFlock 3 to 9 ms. Its syncs wait for a longer chain.

**What this shows:** the general VIF1/VU1 split doesn't pay on the Vita for a game with many
short programs. With the emulation-thread cuts it would at best balance at ~150 ms a game frame
(about 6.5 fps). RE4 at 10 fps with general changes needs the EE (85 ms a game frame) cut by about
half, which nothing tried so far has done (EE code is memory/latency bound: 40% fewer
instructions gave 0-1%).

## 6 Dec 2026: what the EE's 85 ms is (measurements)

`runs/re4/eespeed.sh` gives EE host time per executed guest cycle from perf.csv. Executed cycles a
second = vblanks/s x 294.912M/60 x (1 - idle/total). Note: the `ee_idle` column is
idle / (idle + total), and total already holds idle, so idle/total = r / (1 - r). Read raw, the Vita
seemed to skip half as much as the PC; corrected, both skip the same share.

- RE4 gameplay: **~41.5 ns per executed guest cycle** (~18 Vita cycles), ~2.2M guest cycles of real
  work per game frame (the same on the PC), ~85% of emulated EE time skipped as idle.
- **Not memory-bus contention:** with `gs_ceiling=1` (GPU thread drops all draws) the EE runs at 41.6 /
  41.3 ns per guest cycle, the same as with it (41.6 / 41.6).
- **Not TLB misses:** `mem_bench=1` (new, main_vita.cpp; `runs/re4/mb.sh`) chases random 64-byte lines in
  heap memory:

  | Working set | Latency |
  |---|---|
  | 256 KB | 58 ns |
  | 2 MB | 148 ns |
  | 8-16 MB | 279 ns |

  Keeping the reads inside 64 KB or 1 MB regions changes nothing, so large pages would not help.
  (The 32 MB and memblock cases didn't finish within the run; sleep longer next time.)
- **Not float/VU0 code:** hot EE instructions (by sample share, flgl2 dump) are 42% integer ALU, 13%
  loads, 6% stores, 12% branches, 8% FPU, 5% VU0 macro, 5% lqc2/sqc2.
- **Not library code:** grouped by function, the hottest is 3.2% and the top 20 are 36%. They are RE4's
  own code: a frustum test, a bit-table lookup, game logic. Library code is small: memset 1.5%, a
  sin/cos range reduction 1.8%. Native SDK replacements would give a few percent at most.

So it is ~2.2M guest instructions of ordinary game code a frame at ~18 cycles each. Play's JIT emits
~20 ARM instructions per EE instruction (EE_RECOMPILER.md), so that is about one instruction a cycle,
near what an A9 gets. Yet EeRec's ~40% fewer instructions moved EE time only 2-3%. The open question
is which of these holds:
- (a) the cost is per guest instruction (then the main JIT must emit fewer instructions per guest
  instruction for all code, not only traces);
- (b) it is stalls in guest data and JIT code (then code and data layout matter, not counts).

Without performance counters, the way to tell is to run a captured hot RE4 function in a loop on
the Vita with warm caches, and compare its ns per guest instruction with the in-game 41.5.

## 6 Dec 2026: conditional-branch exits on a flag (patch 0163, on)

A block ending in beq/bne/blez/bgtz/bltz/bgez(al) used to compute the target, select it against
MIPS_INVALID_PC, store it to nDelayedJumpAddr, then after the delay slot reload it, compare, rebuild
nPC and reset the field. Now (`CBasicBlock::EnableBranchFlagExits`, setting `branch_flag_exits`, host
`--no-branch-flag-exits` for the old exits) the branch stores its 0/1 condition in `CMIPS::m_branchTaken`
and the exit tests that flag; nDelayedJumpAddr is never set. Only when the delay slot can't call into
the emulator (the same rule as the exception-free exits; memory ops with the quota poison count as
safe) and is not itself a branch. The slow exit picks nPC from the flag and resets nDelayedJumpAddr
as before, so exceptions and the executor see the same state.

- Exact: PC RE4 gameplay, 11 frames identical with it off and on; 40 host fuzz programs (plain,
  loops, likely) the same off and on, and a broken variant mismatches (the path is exercised);
  Vita fuzz 12 of 12; host tests 45 of 45.
- Vita RE4 gameplay, steady part (after 55 s; the first ~45 s of each run rebuild the JIT cache):
  EE 41.2-41.9 ns per guest cycle off, 40.7 on (two pairs). About 2% of EE time; game fps within
  noise (5.0-5.1). Smaller than the 5-10% guessed from one block's ARM code: other exits and the
  block bodies dominate.

## 6 Dec 2026: where the EE's time per instruction goes (instruction fetch measured)

- **Upper-half register stores: not worth it.** In the hot blocks (186 blocks, 54% of EE samples),
  stores to the upper words of EE registers are 1.2% of the ARM code (plus about as much to compute
  them). Removing them needs proof each one is dead; the ceiling is about 1%.
- **What the hot code is:** 18.8 static ARM instructions per EE instruction, but a typical hot path
  executes only about 9 (0022CFC0: 3 EE instructions, 28 ARM on the taken path; the rest are slow
  exits and memory slow paths). VU0 macro code (lqc2/sqc2/COP2) is 13% of sampled EE instructions and
  about 18.5% of the hot ARM code: each operand reloaded from the context, clamped (2 vmin), and the
  MAC flags built with about 25 NEON instructions.
- **Instruction fetch cost on the Vita** (autostart `icache_bench=1`, `RunICacheBench`, ns per 32-byte
  chunk of code, address order / random order): 4-8 KB 17/17, 16-32 KB 25-27/27-30, 64 KB 34/52,
  256 KB-1 MB 37-40/65-68. Past the 32 KB L1 a line costs about +20 ns in address order and +50 ns
  jumping around (L2 hit; no further step up to 1 MB).
- **Hot code footprint:** 90% of EE samples fall in about 280 32-byte buckets (about 2,250 MIPS
  instructions): roughly 90-170 KB of JIT code, several times the I-cache, which the emulation
  thread's C++ code shares.
- **In the game** (test build, 8 NOPs at every block's link entry, JIT cache off, two pairs): 40.4-40.7
  -> 43.4-43.5 ns per guest cycle. Hot blocks average 6.9 EE instructions (about 1.5M blocks/s), so
  the extra line and 8 NOPs cost about 20 ns per block: about 9 ns to execute, about 11 ns of fetch
  stall (a quarter to half of a full miss). Fetch stalls are roughly 15-30% of EE time: real, not
  dominant. Each ARM instruction removed from a hot path is worth about 3 ns (fetch plus execution),
  2-3 times its bare cost; code size counts, not only instruction counts.
- **Levers this points at:** smaller hot paths everywhere (VU0 macro code first: operands kept in
  NEON registers within a block, MAC flags only when read); hot blocks laid out in execution order
  (address order halves the miss cost past 48 KB); Thumb-2 encoding (about 30% smaller code) would be
  a large code generator rewrite for perhaps 5-8% of EE time.

## 6 Dec 2026: Thumb-2 JIT code (patches 0164/0165, setting `thumb`, off)

The AArch32 assembler can write every instruction as Thumb-2 (`CAArch32Assembler::SetThumb`; the
code generator's `CCodeGen_AArch32::SetThumb`, Vita setting `thumb=1`, `--thumb` in jit_arm_dump and
vu_arm_dump). Each ARM encoding the generators emit is translated at one place (`WriteThumb`): 16 bits
when a form exists and is safe, conditional instructions behind an IT, NEON/VFP re-encoded, branches
16 bits backward and 32 bits forward, "ldr pc, [pc, #-4]" jumps aligned. 16-bit forms set the flags
outside an IT, so they are used only while the flags are dead: the code generator marks each
statement's start dead unless the previous one left flags for it (pinned subs, CMPSELECT_P1/P2).
Functions, chained thunks and link entries get the low address bit (CMemoryFunction::SetThumb, link
entry offsets | 1); the JIT cache relocates Thumb movw/movt and its fingerprint includes the mode.
Constants that only ARM can encode (rotated across bit 0, 0x80000007) go through a register.

- Checks on the PC: all 221,470 EE branch targets of an RE4 RAM dump compile; the hot blocks'
  Thumb code disassembles to the same instructions as the ARM code (279 of 279, apart from the
  stack slot order that also differs between two ARM runs), and every flag reader still reads the
  flags of an ARM flag setter; VU1 microcode (vu_arm_dump) the same. On the Vita: RE4 gameplay
  pictures normal, no crash (one bug found there: CMemoryFunction::CreateInstance dropped the mode).
- Size: hot blocks 10% smaller (weighted 1,112 -> 1,002 bytes), all of RAM 19% smaller. 65% of the
  instructions stay 32-bit: context loads/stores through fp (r11, a high register; 36% of them have
  an offset under 128 and would be 16 bits with a low base register), NEON/VFP, movw/movt, forward
  branches.
- Vita RE4 gameplay (two pairs, after 55 s): EE 40.9/40.7 ns per guest cycle off, 41.1/40.5 on; game
  fps 4.97/5.07 off, 5.08/5.15 on. No measurable gain: the 10% the hot paths lose is not enough, and
  mixed 16/32-bit code fetches no better per byte here. Left off. Further steps (low context base
  register, forward branch relaxation) would bring the hot code to perhaps 80%; not worth it on this
  result alone.

## 6 Dec 2026: VU0 macro code and more Thumb, measured (patch 0166, setting `vu0_vector_moves`, off)

Where the hot VU0 blocks' time goes (`ee_vu0_share.py`; main path = link entry to the first exit,
conditional branches not taken; RE4 gameplay run bf1on). VU0 blocks are 13% of EE samples. Their
main path is 11.2 ARM instructions per EE instruction:
- integer work (addresses, lqc2/sqc2 range checks, GPRs) 36%, 32-bit context loads/stores 13%;
- 128-bit context traffic (`add ip, fp` + vld1/vst1) 16%;
- clamps (vmin.s32 + vmin.u32 per operand) 7%;
- flags 10% per FMAC (sticky accumulate 4-7 instructions), plus about 70 instructions where each
  FMAC run ends: MAC flag from the last result (constant loads, vtbl, vpaddl), the sticky flags
  from the accumulator, and two flag pipeline ring writes.
Weighted by samples, lqc2 is the hottest VU0 instruction (2.95% of instruction slots); all FMAC
instructions together are about 3%, vmr32 0.19%, qmtc2 0.39%.

What helps, measured on the main path:
- **QMFC2/QMTC2 as one 128-bit move** (`CCOP_VU::g_vectorMoves`, Vita `vu0_vector_moves=1`, host
  `--vector-moves`, jit_arm_dump `--vector-moves`; in the JIT cache fingerprint). The four 32-bit
  word moves made the VF register "aliased", so the allocator never kept it in a NEON register.
  11.2 -> 10.7 per EE instruction. Exact on the PC (RE4 gameplay, 12 frames identical, same
  primitive count). Vita RE4 gameplay (two pairs): EE 41.2/41.0 ns per guest cycle off,
  41.0/40.9 on; game fps 5.12/5.15 off, 5.17/5.29 on: within noise. No crash; the pictures could
  not be checked (the screen showed the shell during the runs). Left off.
- **VF registers kept across guest memory ops** (measured with them marked safe): 10.7 -> 10.3. Not
  done: a memory handler can start or stop VU0 (VIF0 MSCAL by DMA, waits on VU0), which copies
  the VF registers between the EE and VU0 contexts, so they would have to be stored before and
  reloaded after only the slow path's handler call: a register allocator change for about 0.5%.
- **The flag pipeline ring in macro mode**: the EE context's pipeTime never moves, so only the
  newest slot matters, but CFC2, Vu0StateChanged's flush and the forwarded loads all read the ring;
  skipping it saves about 20 instructions per FMAC run (about 1% of EE time) at that risk. Not done.
- Clamps can't be dropped exactly (an FMAC result can overflow to infinity; the next clamp turns it
  into the PS2's maximum).

Altogether the VU0 macro code can lose perhaps 2-3% of EE time: it is not a large lever.

**More Thumb, estimated** (hot blocks, Thumb code): a low context base register would make 4.4% of
the bytes 16-bit instead of 32-bit, short forward branches 2.1%. That is hot code at about 84% of
ARM instead of 90%. The first 10% gave nothing measurable, and the context register is r11 in
EeRec and VuRec too. Not done.

## 6 Dec 2026: hot code layout (patch 0167, setting `ee_hot_layout`, off)

Every N seconds (Vita `ee_hot_layout=N`, `ee_hot_layout_kb` the budget, default 256; host
`--ee-hot-layout N`) the profiler hands the EE block starts it sampled to `CEeExecutor::RequestHotLayout`.
Before the next Execute, the sampled blocks are copied (`CBasicBlock::MoveCode`: the code is position
independent, as JIT cache imports already rely on) hottest first, each followed by its hottest sampled
successor, into one contiguous range of the JIT pool (`CJitPool::BeginArena`/`ArenaAlloc`, the highest
free range; only the EE thread's allocations go there). The links into each moved block are made
again (`RelinkIncoming`, its own loop links included) and the indirect table is cleared. Not done
while tier 2 regions or EeRec are on. perf.csv: hot_layouts, hot_blocks, hot_kb.

- Exact on the PC (RE4 gameplay, a layout every 2 s: 7 layouts of 218 blocks, 255 KB; 12 frames
  identical). Vita: no crash, 7 layouts a run.
- Vita RE4 gameplay, EE ns per guest cycle: 256 KB: off 40.8/41.4, on 41.3/41.4. 64 KB: off
  41.1/41.2, on 41.2. No gain. Left off.
- Why: whole blocks are laid out, and a hot block averages about 1.8 KB (64 KB held 36 blocks)
  while its main path is a few hundred bytes; the rest is slow paths, exits and literals. The
  hot paths stay as spread out as before, one or two cache lines each with cold code between them,
  so contiguity changes little. What would pack them is hot/cold splitting: the code generator
  writing slow paths and exits to a separate cold area, so a block's main path is all that sits in
  the hot range (an estimated 30-40 KB for RE4's hot set instead of 100-170 KB).

## 6 Dec 2026: hot/cold splitting of JIT code (patches 0168/0169, setting `split_cold`, off)

With `split_cold=1` (ARM code only, not Thumb) the AArch32 code generator splits each block after
its last chained exit, which nothing falls through: the prolog, the main path and both exits
(a loop's back edge is one of them) stay hot, with their literals; the out-of-cycles path, the
epilog, the memory ops' slow paths and the other literals go cold. `CMemoryFunction`'s split
constructor puts the cold part at the top of the JIT pool (`CJitPool::AllocHigh`, within 30 MB
of the hot part, so ARM branches reach), and re-encodes the branches that cross the split (the
assembler records them while resolving labels). A block is placed whole when no such range is
free. Link slots, patching and `CreateInstance` go through `GetAddress(offset)`. The JIT cache
stores split blocks contiguous, with the split offset and the crossing branches after the relocs,
and `split_cold` has its own cache file (`.split`).

- Checked: `tools/jit_split_check.py` compiles blocks with `jit_arm_dump --split-cold`, which
  writes the cold part 128 KB after the hot one, and disassembles both parts. Every branch target
  in RE4's RAM (221,470 blocks, all split, 2.48 million crossing branches) has no PC-relative
  reference into the gap or out of the code. 30% of code bytes are cold. The PC build is
  unchanged (12 frames of RE4 gameplay identical). Vita: no crash. The pictures could not be checked.
- The first version split after the first chained exit, which put the taken branch out of line.
  That was slower, and splitting after the last exit fixed it.
- Measuring it needed two cache fixes. Split blocks were first not cached at all, so they were
  compiled again on every run: 27-34 blocks/s (92-113 ms/s) against 7 off. Then the shared
  cache file was wiped on every switch between the modes, because `split_cold` changes the cache
  fingerprint. Each code-changing setting needs its own file to be compared fairly: earlier A/Bs
  of `thumb` and `vu0_vector_moves` were measured with warm-ups but on a shared file.
- Vita RE4 gameplay (each measured run after a warm-up in its mode, compile load equal at 5-22
  ms/s): EE ns per guest cycle off 41.5/41.9, on 40.0/40.4 (3.6% less), on with `ee_hot_layout`
  41.5/41.0. Game fps off 5.00/4.95, on 4.85/4.93: no change. The EE thread is idle about 46% of
  the time, waiting on the others, so a faster EE doesn't raise the frame rate here. Left off. It
  is worth turning on once the EE is what limits the frame rate.

## 6 Dec 2026: idea sweep measured (docs/IDEA_SWEEP_2026-12.md)

RE4 gameplay on the Vita, `gp.sh` 100 s runs, two rounds each, game fps:

- **SPU2 mixer on core 3 (`spu_core=3`, now the default; core 2 when core 3 is not available):**
  5.17/5.22 against 4.95/4.98 on core 2 (+4.6%). The mixer (priority above the VU1 worker) took
  the worker's core for 27-30 ms a game frame. Core 1 (the GS core) is much worse: 3.68/3.73.
- **Direct block exits (patch 0172, `direct_exits`, now on):** a linked exit's
  `ldr pc, [pc, #-4]` and literal becomes a direct `b` to the linked block; unlinking restores
  the `ldr` (the literal always holds the target, so moved or copied code re-encodes its
  branches). `icache_bench` with literal exits: 15 ns a chunk within L1, but 71-106 ns against
  33-52 for `b` at 48-64 KB of code (the literal load pulls code lines into the data cache).
  RE4: EE 40.4/40.2 ns per guest cycle against 41.8/42.0; game fps 5.28/5.38 against 5.20/5.12.
- **IOP module calls by stub address (patch 0170, `import_call_cache`, off):** exact (PC frames
  and IOP call counts identical), 5.10/5.25 against 5.20/5.20: no gain. The IOP's volume is
  interrupts (about 2,400 a vblank) and RETURNFROMEXCEPTION, not module calls (about 330).
- **`vif_publish_batch` for merged records (patch 0171, off):** VIFqueue 56-58 to 43-44 ms a
  second, PC frames identical, fps 5.20/5.20 unchanged. Left off.
- **GS mailbox calls kept inline (no `std::function` heap allocation):** PC frames identical,
  Vita fps unchanged and gs send time not lower. Not kept.
- **`iop_thread=1 iop_core=3` with the mixer on core 3:** 4.83/4.67, worse (they share core 3).
- **T1_COUNT idles (not kept):** the reads that trigger them are timestamp reads in a timer
  interrupt handler, not poll loops. Counting only one block's repeated reads as waiting: PC
  frames identical, 393 game frames in 900 vblanks either way. They do not throttle the game.
- **Per-slice housekeeping:** EEticks is about 4 ms a game frame; not attempted.

The emulation thread is not what limits RE4 now: the VU1 worker is (its RE4 paths `Re4Skin`
and `Re4Vu1Hle`). Next: VU1 programs translated ahead of time for any game (plan to come).

## 7 Dec 2026: XGKICK packets parsed on the worker, SPU reads that apply queued writes (both off)

Where the emulation thread goes now (Vita, RE4 gameplay, ms per second, after 50 s): default
(`Re4Skin`): EE 440, VIFcopy 105, IOP 65 (+ kernel 40, io 18), VIFqueue 54, relayDirect 52,
relayWorld 35, VIFlock 9-18, VU1relay 13-15, SPUread 13. With `re4_skin=0` (skinning through VuRec,
the general path) the XGKICK relay is large: VU1relay 82-87, VIFlock 52-56.

- **`kick_preparse` (Vita, host `--kick-preparse`):** the VU1 worker parses each XGKICK packet
  (PACKED/REGLIST, no IMAGE or SIGNAL) into GS register writes (`CGIF::Preparse`); the relay
  appends them and leaves the GIF as its own parse would (`CGIF::SubmitPreparsed`). PC, threaded
  VU1: all 642,097 kicks preparsed, screenshots identical to two runs without it. Vita,
  `re4_skin=0`, two pairs: VU1relay 82-87 -> 65-68 ms/s, but the worker's kick time rises by
  about 50 ms/s and the emulation thread waits for it instead (VIFlock 52-56 -> 69-88); game
  frames 450/470 against 464/470. Default config: 527/524 against 533/527 (little relay to cut).
  **Off.** Parsing costs the worker more than it saves the relay, and the worker is the limit
  whenever the emulation thread gets faster.
- **SPU reads (SPUread):** on the PC (`--mtspu`, new count) 815 of about 1,050 waits are for
  queued register writes, 270 for a block being mixed. `spu_steal_writes` (host
  `--spu-steal-writes`): the reader applies the writes at the queue's front itself under the
  lock, as the worker would next (PC screenshots identical; 3,043 writes applied by readers).
  Vita: SPUread 9-11 -> 6-7 ms/s, within the run above (no fps change). **Off;** small.
- VU1 programs (`docs/VU_AOT_PLAN.md`): only the pipeline timing fields promoted across the
  program: 24.23 ARM instructions per VU cycle against 24.21 (0 mismatches). The stores it saves
  come back as phi moves.
- VU1 programs, known pending write masks (`vuaot_known_masks`, on; `docs/VU_AOT_PLAN.md`): the
  program-level known-field pass follows the `pipeFmacWrite` lanes as sets of constants, so stall
  checks with the same answer on every way fold, their branches become jumps and stores of what
  a slot already holds go. PC 24.21 -> 22.94 ARM instructions per VU cycle, 0 mismatches (PC and
  Vita). Vita `re4_skin=0`, vuaot on: +2-3 game frames in 120 s and the VU1 thread 2-3 points
  less busy, in three pairs.
- VU1 programs, MAC flag work moved to the exits that need it (`vuaot_mac_sink`, on;
  `docs/VU_AOT_PLAN.md`), plus an exact clamp peephole: PC 22.94 -> 20.87 ARM instructions per VU
  cycle, 0 mismatches (PC and Vita). Vita `re4_skin=0`: no clear change in game frames in three
  pairs; the emulation thread (about 94% busy) is the limit.
- **VIF1 ring 8 MB (patch 0175, default; `vif_ring_kb`):** with `direct_ring_ref`, DIRECT parts held
  for the GS thread filled the 4 MB ring, so the EE thread waited (VIFlock) or copied kicks out
  (DetachRingKicks). At 8 MB both are 0. Vita, RE4 gameplay, two pairs: 469/472 -> 502/501 game
  frames in 120 s (+6.5%); 16 MB gave 495/493. PC screenshots identical to 4 MB.
- **500 MHz CPU through a PSVshell profile: +9.2% RE4 gameplay.** The app's own request for 500
  is refused (0x802B0000, so `cpu_mhz=500` stays off). PSVshell 1.1 sets it from a per-app profile
  (ur0:data/PSVshell/profiles/<title ID>), which must be made with PSVshell's own menu (SELECT + UP
  to its full menu, CPU 500, save): its file is 28 bytes. The first try used a 40-byte file written
  by hand and hung the Vita at start, between the "core 3" log line and the clock setup (likely
  PSVshell reading the bad fields). The app now logs each clock step before it runs (log.txt:
  "clocks before", "clocks: setting ..."); under the profile it starts at CPU 500, bus 222, GPU 41,
  xbar 111 and raises GPU to 222 and xbar to 166. Vita, RE4 gameplay, 90 s, two pairs with a warm
  JIT cache: 382/375 game frames at 444 -> 414/413 at 500 (+9.2%), battery 29 C throughout. The
  clock guard thread (acts only above 444) drops to 444, then quits the app, at `clock_guard_c`
  (42 C) battery temperature or low battery.

## 13 Dec 2026: quiet-Vita re-measure, and why the VIF1 chain stays on the emulation thread

Since 12 Dec, three gains are on by default: `spu_reader_helps` (+20%), `spu_priority=64` (+5.6%)
and the VU1 relay on core 3 (+7%). RE4 gameplay is now ~6.5 game fps (120 s runs: 637-657 game
frames). The drop seen on 12 Dec came from a Vita Lab screen viewer left open on the PC, which kept
core 3 70-83% busy.

**Shelved settings re-measured on the quiet Vita** (baselines 637-651): native_int 645,
dispatch_stubs 639, dma_chain_prefetch 648, ring_prefetch 648, vif_source_prefetch 640,
vif_publish_batch=8 639, ee_hot_layout 639, vif_copier=0 641, vif_copier_min=256 648,
vif_copier_spin_us=200 644, iop_thread 603/593 off: all noise.
- Worse: split_cold 601, eerec 623, vif_ring_kb=2048 553, vif_zero_copy 349/399.
- vif_copier=0 with publish batches of 8/32: 630-638. The copy moves to the emulation thread
  (+100 ms/s) while queueing and the DMA end get cheaper (-50 ms/s).
- GXM against GL: 647/648 against 644/641, equal.

**The emulation thread (pmu_sections):** EE code ~35% (IPC 0.56; 21% of its cycles are instruction
fetch stalls, 11% data stalls), VIF1 feed ~25%, IOP ~14%. The VU1 worker is busy 55-63% and the
emulation thread waits for it ~1% of the time, so a cheaper VU1 does not raise the frame rate now.

**VIF1 chain on another thread: not built.** A probe (not kept) measured three things:
- RE4 sends a game frame's VIF1 data as one source chain (about 640 chains per 120 s).
- The emulation thread walks each chain in a single D1_CHCR write: 29 ms per chain, ~15% of the
  thread. The chain's end is visible to the EE (D1 interrupt enabled).
- After the chain, the EE's next access that would have to wait for an offloaded chain came within
  0.5 ms in 603 of 645 chains: the EE goes idle. Its other next accesses are SIF1 registers.

So an offloaded walk would overlap only the EE's idle time. If the idle EE waits for the chain's
end, emulated time passes and the game risks a fourth vblank per frame (it takes 3: vm 19.7 fps
against 6.6 game fps). Holding this end before (vif_zero_copy, 5 Dec) cost 4.9 -> 3.3 fps.

## 13 Dec 2026: the VIF1 chain on a thread of its own (vif1_chain_thread, patch 0190): correct, but slower on the Vita

RE4 sends one VIF1 source chain per game frame, and the emulation thread walks it inside the D1_CHCR write. That's about
29 ms per chain, roughly 15% of core 0. The question was whether the walk could run on another core while the EE runs on.

**Test first: can the game take a late chain end?** A test build reported the end (STR, the D_STAT bit) this many EE
cycles after the walk. On the Vita, RE4 kept its 3 vblanks per game frame with no frame loss at every delay:

| Delay (EE cycles) | ~ms emulated | Game frames / 120 s | vblanks per frame |
|---|---|---|---|
| 0 | 0 | 566, 629 | 2.99, 2.96 |
| 1,000,000 | 3 | 635 | 2.94 |
| 3,000,000 | 10 | 633 | 2.96 |
| 6,000,000 | 20 | 627 | 2.95 |

(The first test build froze the game. That was a bug in the test, not a limit of the game: a countdown that went below
zero read as "no end pending" and dropped the end.)

**The offload (vif1_chain_thread=1, off by default).** When the EE starts a VIF1 source chain (from memory, not MFIFO,
not a stall drain channel, asynchronous VIF1 only), the walk runs on its own thread. Its end is kept until the EE
joins the walk, which happens:
- at a tick count once the walk is done, or after vif1_chain_budget EE cycles (6,000,000);
- before IO that can touch DMAC, VIF, GIF or GS state. Timers, IPU, DMA channels 3-9, D_STAT, D_PCR, INTC, SIF and GS
  reads don't wait. The walk never writes D_STAT, and GS reads see queued data late anyway;
- before VU1 memory and register access, save/load and reset.

Meanwhile VIF1 and GIF DMA resumes wait. On the chain thread, VIF1 data is copied into the ring directly, not through
the VIF1 copier.

**PC check (RE4 save state, 400 vblanks; Silent Hill 2 boot, 1,500 vblanks):** the same game frames (144 vs 143-144).
Screenshots are pixel-identical at every checkpoint (RE4 4/4, Silent Hill 2 5/5, about 3,900 chains offloaded). The EE
waited for the walk on 2 of 150 chains.

**Vita (RE4, 120 s, after a warm run):**

| Setup | Game frames, chain thread off | Game frames, chain thread on |
|---|---|---|
| Chain thread on core 3 (copier on) | 616, 623 | 536, 500 |
| Chain thread on core 2 / core 1 | 619 | 375 / 417 |
| Core 3, data copied by the chain thread | 552, 619 | 491, 483 |
| Copier off; copier off with chain priority 170 | 628 | 509; 476 |

On the Vita a walk takes 85-110 ms on cores 1-3, against 29 ms on core 0, because those cores are full:
- core 1: UI/GPU;
- core 2: the VU1 worker;
- core 3: relay, SPU2 mixer and copier, which reads 100% busy either way. With the chain thread on core 3 the
  copier did 0.3M of its usual 1.95M jobs, and the VU1 worker took up the copies.

The EE then reaches a GS register write (the frame's display setup) before the walk ends and waits for it, on 500 of
about 520 chains.

**Kept off.** The offload is correct, but it moves work to cores that have no room. Revisit it once another change (the
IOP on its own core, a cheaper VIF1 feed) leaves a core with real spare time. vu1sync.txt reports "VIF1 chain thread:"
with chains, walk time, EE waits and what the EE waited for.

## 13 Dec 2026: the IOP on its own core, measured again before building a looser version

The first of the three design changes was to move the IOP onto its own core with looser sync. Before building it, I ran
the existing IOP thread (patch 0093) on today's build. It already lets the IOP run a few slices behind the EE. RE4, 120 s:

| Setup | Game frames |
|---|---|
| IOP on the emulation thread (two runs) | 620, 622 |
| IOP thread on core 2 | 574 |
| Core 2, iop_batch=8 iop_lag=32 | 578 |
| Core 2, priority 150 | 573 |
| Core 3, iop_batch=8 iop_lag=32 | 586 |

Every setup was 6-8% slower. Where the time went on core 2 (share of the emulation thread):
- EE time fell from 0.544 to 0.480. The IOP's ~0.10 left core 0 as intended.
- A new wait for the VU1 worker took 0.142 (VU1quiet) and erased the gain.
- The IOP thread itself was busy 15% and waited on wakeups for the rest. Lag waits were small (IOPlag 0.018).

The sync isn't what costs here: the IOP waits were only ~3%. Core 0 is no longer the only limit. When it gets faster, it
waits for the VU1 worker, and the VU1 work then shares a core with the IOP. Looser IOP sync can't change that, so the IOP
redesign is not worth building now. The VIF1 chain thread above shows the same thing. The next gain has to cut work on
the VU1 worker and GS side, which is the third design change (general high-level VU1 graphics). That moves up to next.

## 13 Dec 2026: Silent Hill 2 ran out of memory on the Vita; the relay backlog (relay_backlog_flush, patch 0191)

Silent Hill 2 crashed on the Vita about 100 s in (std::bad_alloc), in every setup (VuRec, vuaot, plain JIT, smaller GPU
texture budget). The heap grew in steps from 107 to 228 MB, against a 240 MB heap. With `alloc_track=1`, the growing
blocks came from `CVpu::DetachRingKicks`: 1,012 blocks, 57 MB of VIF1 ring data copied out for kicks still queued for the
relay. The queue held 10,911 kicks at the end.

Cause: the emulation thread holds the GS front end lock except while EE code runs. In a scene where the EE mostly idles,
it holds the lock nearly all the time. The relay thread then seldom gets in (39,000-55,000 lock misses), and the
emulation thread doesn't relay with the relay thread on. Nothing drained the queue. The PC is fast enough that it didn't
happen there. With `relay_thread=0` the queue stayed empty and the heap stopped at 171 MB.

Fix (`relay_backlog_flush`, default 512 kicks; host `--relay-backlog-flush`): at its per-slice VU1 step, the emulation
thread holds the lock already. When 512 or more kicks are queued, it relays them itself. The same kicks go in the same
order under the same lock; only the thread changes.
- Vita, Silent Hill 2, 180 s: no crash; the heap stays at 171 MB; 13 backlog flushes. At a limit of 64: 885 flushes,
  also no crash.
- RE4, 120 s: 602/656 game frames with it, 646/627 without (noise).
- PC RE4, limit 64 against off: 1,059 flushes. Screenshots match where two runs of one build match (frames 200 and 300
  differ between two identical runs as well).
- PC SH2, 9,000 vblanks: 472 flushes at 512; the relay thread still relays nearly all kicks.

With `relay_thread=0`, the Silent Hill 2 run also ended in a crash after about 143 s, with no message (crash.txt
empty). That's a different crash and not looked at yet.

## 13 Dec 2026: VU1 time per program on the Vita (Silent Hill 2), and kicks queued a slice at a time (patch 0192)

**Which VU1 path is fastest for SH2 gameplay** (`runs/sh2v/sgp.sh`, state_gp, 120 s, warm caches): the VuRec
blocks (default) 272/274/273/273 game frames, whole programs (`vuaot=1`) 223/236/249/249, Play's JIT
(`vurec=0`) 228/234. VuRec stays the default. SH2's wall is still VU1: the emulation thread waits 129 ms a game
frame for it, and the VU1 worker spends 60% of its time in VIF commands (its VU1 programs).

**`vu1_stats=1` now times programs on the VU1 worker** (vu1prog.txt: starts, VU cycles from pipeTime, ms,
us per start; whichever code runs the program). Per start, VuRec against vuaot (two runs each, the same to
within 1%):

| program | VU cycles | VuRec us | vuaot us |
|---|---|---|---|
| 00C0 | 975 | 149 | 172 (193 after the hash change, noise in the cache) |
| 1EB8 | 1993 | 143 | 129 |
| 0030 | 710 | 84 | 79 |
| 0E50 | 1412 | 109 | 104 |
| 0070 | 481 | 50 | 102 |
| 0568 | 1508 | 153 | 131 |
| 0090 | 72 | 35 | 828 (refused: D/T bit) |

vuaot is faster on most programs (5-15%) but far slower on 0070 and 0090, and those lose it the race. Not the
check of code ranges: a word-at-a-time hash straight from micro memory, and a refused program checking only
its own start (not all 16 KB), changed none of the numbers (kept: cheaper, PC verify 0 mismatches). Why 0070
and 0090 cost so much under vuaot is still open.

**00C0 is kicks:** about 14 XGKICKs a start (88 MB of 205 MB kicked in 300 PC frames). PC samples (gdb,
`--mtvu --vu1-async --relay-thread --vif-copier`): the VU1 worker waited on the kick lock in QueueXgKick in 3
of 22 busy samples, while the EE thread held it in FlushPendingXgKicks freeing the popped kick. Two changes
(patch 0192):
- FlushPendingXgKicks moves the front kick out under the lock and frees it after (always).
- `kick_batch` (on; host `--no-kick-batch`): the worker keeps the kicks of one slice of VU code
  (ExecuteInternal, or a native program) and queues them under one lock at its end, in order. Everything
  else the worker queues happens outside those slices, so the order of the GIF's input is the same.

PC: 00C0 21.6 -> 15.4 (the free) -> 12.2 us a start. RE4 screenshots identical with and without
`kick_batch`. Vita, SH2 (two pairs): 00C0 150 -> 132 us a start, game frames 276/278 against 273/274. RE4
642 against 632/646 (no change).

## 13 Dec 2026: Namco Museum to full speed (idle stretch, patches 0193-0194)

Namco Museum's gameplay ran at 48-50 vm fps on the Vita, with the emulation thread 91-97% busy, mostly in idle waits:
the EE waiting for a vblank or a flag, the IOP idle. Changes, all general:

- **Idle stretch (`idle_stretch`, now 8; host `--idle-stretch`; 1 turns it off).** When the EE is in a pure wait (the
  idle thread, or the same idle loop as the slice before) and the IOP is idle with nothing in flight, the next slice
  is up to 8 slices long. It ends at or before the next event: vblank, hblank (when its interrupt is on), the SPU
  update, EE timers, IOP root counters, IOP thread wake-ups, CDVD and memory card delays, the SPU IRQ. Each event is
  handled at the same point as without the stretch. PC check: Namco's EE RAM, EE COUNT, PCs and IOP time identical
  at all 2,601 vblanks, stretch 8 against off. Screenshots identical (RE4 16/16, Namco 12/12 with the same name).
  - It became exact only after a fix: an idle-loop block flagged idle on the pass that left the loop too. A stretch
    there delayed what came next (Namco: a SIF DMA, so an IOP thread started late). Now an idle-loop block flags
    idle only when its branch goes round again.
  - The checks cost time where they never find room (RE4, SH2: about 1% fewer game frames). After 256 checks with
    fewer than 8 stretches, only one idle slice in 16 is checked for the next 4,096. With that, RE4 605/608 game
    frames against 608/609 off, SH2 300/301 against 300/302.
- **Poll loops with no counter (`poll_loop_flag`, on).** A multi-block loop that only reads memory and leaves on
  what it read is idle like the one-block pattern (Namco's loop at 0x8F8B50). The first version broke RE4 (vm 49
  but 2 game fps): it flagged a wait on a word at 8(sp) whose condition holds at once, so the slice ended every pass.
  The fix above (idle only when the loop goes round again) fixed that too. The flag is part of the JIT cache key.
- **One-block waits with subtraction.** The idle-loop pattern accepted `addu` but not `subu`, so a frame count
  wait `while(count - start < n)` spun at full cost (Namco's boot, 0x103FB0 and 0x104068). It now also accepts
  `subu`, `and`, `or`, `xor`, `nor`, `daddu`, `dsubu`, `srl`, `sra`, `andi`, `ori`.
- **16-bit image sources** kept within 1 MB (`image_source_kb`; Namco's most was 1.9 MB, at 1 MB the same tiles
  but 0.1%), and their conversion to 32 bit done 4 texels at a time (NEON), adjacent tiles as one run. Exhaustive
  check over all 65,536 colours and TEXA/AEM settings: no difference.
- **Display from GS memory.** Each flip updated 640x448 of a 1024x1024 texture still read by the GPU, so the GXM
  device first copied all 4 MB out of GPU memory: Namco's logo screen ran at 9.6 fps with the GPU thread's flip at
  850 ms/s. The picture is now set as a whole texture of its own size, and the CT16 conversion is vectorised
  (checked against the old conversion on 5.7 million pixels: no difference). The logo screen went to 22-23 fps.
- **Host shutdown crash** (Silent Hill 2, now and then): the movie HLE was disabled while the emulation thread
  could still be in its vblank hook (`CMpegHle::PatchMemcpy` reading through a null RAM pointer). Both front ends
  now pause the VM first.

Vita, Namco gameplay (pad presses through the menus, then gameplay; 120 s runs):

| Build | Menus/2D vm fps | Seconds at 57+ fps (of 78 from 40 s) | Emulation thread |
|---|---|---|---|
| stretch off | 49.5-50.4 | 5 | 97% |
| stretch 8 | 57.8-57.9 (median 59) | 73-74 | 70% |
| all of the above (final build, two runs) | 56.5/56.6 (the phase now starts at 22 s, so it holds more of the boot) | 76 of 88 from 30 s | 70% |

The remaining seconds under 57 are the end of the run (EE RAM dump) and the intro screens. The report's verdict:
meets the 60 fps goal. Boot reaches full speed at 22 s (was 30-33 s): the frame count waits at 26 fps are gone. Still
slower: the logo screen (26 fps, now EE bound) and an intro at 23-35 fps (the GIF feed busy with image uploads).
RE4 608-609 and SH2 300-301 game frames on the final build, as before.

## 14 Dec 2026: TimeSplitters (patches 0195-0198)

TimeSplitters (USA) v2.00 booted but loaded slowly and, depending on timing, hung on its first level. Fixes, all
general:

- **Disk-ready reply delay (`disk_ready_us`, 1000; host `--disk-ready-us`; patch 0195).** Play!'s
  sceCdDiskReady(0) answered after 16,666 us, and TimeSplitters calls it before every read, so loading crawled.
  1 ms now.
- **Kernel idle loop slices run no code (`idle_loop_skip`, on; host `--no-idle-loop-skip`; patch 0196).** A slice
  that starts in the kernel's idle loop with no thread ready and no interrupt pending returns at once. The loop
  only calls the scheduler, which would pick the idle thread again; any thread made ready comes with an
  interrupt, whose exit reschedules. TimeSplitters made about 10,000 of those calls a second on the Vita (4.5M
  of its 4.7M idle slices on the PC run no code now). Emulation thread kernel time in gameplay: 17-19% to 1%.
- **Interrupts raised between slices taken after the slice's first block (`slice_start_interrupts`, on; host
  `--no-slice-start-interrupts`; patch 0197).** In Play!, an interrupt asserted between slices (vblank end,
  timers) waited for the next IO write and was taken just after it. In TimeSplitters that write was a GIF DMA
  kick: the game's main thread sends a 6-qword IMAGE tag (from 0x2B70A4), polls, then sends the data (0x2B7138),
  and its vblank handler (0x2CF030) sends GIF DMAs of its own. Taken between the two halves, the handler's packet
  broke the PATH3 transfer and VIF1 stopped with an error. Upstream Play! has the same behaviour.
  - A first version took the interrupt before any code ran. Namco Museum then hung at boot: its vsync wait
    (0x90EBE0) clears INTC_STAT's vblank-start bit, then polls it with the interrupt enabled. Taken at once, the
    kernel acknowledged the bit before the loop could see it. Emulators test for interrupts at block ends, so
    the poll's block sees the bit first. Now the slice runs one block, then takes the interrupt. In the kernel's
    idle loop it is taken at once (nothing there polls).
  - PC check: twelve disk-ready delays from 100 to 16,666 us all reach gameplay with no VIF1 error; Namco boots.
- **VU1 worker profile (patch 0198):** the worker's program execution has its own section (`VU1jit`), apart
  from VIF commands.
- Vita: autostart `pad_frames` (as `pad_script`, but VM frames, like the host's `--press`) and `PAD_FRAMES` in
  tools/vita_game_test.sh, so a menu path does not depend on the speed.

Something that looked like a cost and was not: the game reads back its whole Z buffer every frame (640x224
PSMZ24 at 0xA0000, through VIF1). On the Vita those read-backs take 0.4 ms a second in all. A version that
served each read the previous one's data saved nothing and was dropped.

Vita, TimeSplitters (menus, Arcade, Tomb level with bots; 200 s runs, gameplay from about 140 s):

| Build | Menus vm fps | Gameplay vm fps (light view / heavy view) | Emulation thread |
|---|---|---|---|
| before (loading fix and interrupt fix only) | 30-58 | 13-15 / 8 | 86-95%, kernel 17-19% |
| with idle_loop_skip | 30-58 | 16-17 / 8-8.4 | 86-94%, kernel 1% |

The view decides: the game's bots move on their own, so a run lands in a light view (16-24k GS register writes a
frame) or a heavy one (82k a frame, 1.3 MB of VIF1 data a frame).
- Light views: the emulation thread is the limit (EE 34-40%, IOP 10%, VIF/GIF relay about 10%).
- Heavy views: the VU1 thread is 88-94% busy, 65% of it in VU1 programs, all run by VuRec (0 blocks left to the
  JIT, about 15 ARM instructions per VU pair). The EE profile is flat; the top block, a VU0 macro matrix loop at
  0x2D5EA0, has 5.8%.

RE4 616 and SH2 303 game frames (608 and 300 before), Namco 56.5/56.6 fps in menus (as before), all on the final build.

## 14 Dec 2026: VU1 worker in TimeSplitters' heavy views (VuRec codegen, patch 0199)

In heavy views the VU1 worker is 88-94% busy. Its time (v8a): VU1 programs (`VU1jit`) 53.5%, VIF unpack 12.5%,
VIF commands 10.1%, dispatch outside the JIT (`VU1`) 9.8%, kicks 4.7%, idle 9.4%. The comparable measure across
runs is microseconds of a section per GS register write (the bots move on their own, so views differ run to run).

- **Bulk unpack of V3-32 and V4-8 (`bulk_unpack_more`, on; host `--no-bulk-unpack-more`; patch 0199).**
  TimeSplitters unpacks V3-32, V4-32 and V4-8 without a mask, CL = WL (119M values in a 4,200-frame PC run). Only
  V4-32 and V4-16 went the bulk way (values straight from the source once the stream's buffer is used up).
  V3-32 (12 bytes, the fourth lane 0) and V4-8 (NEON widening) do so now. PC check: a temporary self-check
  decoded each of 1.6M bulk runs again the per-value way; values and stream state (buffer, position, bytes left)
  matched in all. Vita: VIF unpack 0.162-0.165 us per GS write against 0.213-0.226 off (-25%, about 3% of the
  worker).
- **VuRec ARM codegen.** The VU1 pointer field is pinned in r10 (`vurec_pin`). Spills choose the value used
  furthest ahead (`vurec_spill_next`). Phi values share their arguments' registers where free (`vurec_phi_hints`).
  The scheduler limits live scalars (`vurec_sched_gpr`, 6). Pointer fields are reloaded after calls rather than
  kept, CSE no longer drops them at calls, and 2^k-1 And masks use ubfx. PC estimate: 40.0 to 39.2 ARM
  instructions per VU pair. Vita ARM lockstep (`vurec=2 vurec_lockstep=1`): 835,584 block runs, 0 mismatches.
  Vita A/B: neutral within noise (VU1jit 0.79-0.84 us per GS write on, 0.88-0.98 off, but views differ). Kept, as
  the switches cost nothing.
  - Two bugs found on the way: the VUREC_DUMP_BLOCK dump had been put between an `if` and its `else`, so no ARM
    function was made (crash at the first block on the Vita, in GetCode with a null object). StoreRefMasked kept
    its lanes in r0, which can be the base of the address when the pointer is reloaded; they go through r2 now.
- Tried and dropped: a ceiling on MAC flag updates (no change, 0.78-0.79 us per GS write); field promotion of
  straight-line code (`vurec_promote_straight`, off: 40.5 instructions per pair against 39.3); the vurec=3 bench
  mode as a measure (the same block from 0.46 to 0.81 us between runs).

Where TimeSplitters stands (gameplay, from 150 s): light views 16.7-20 vm fps (16-23k GS writes a frame; the
emulation thread is the limit), heavy views 7.8-8.5 (88k a frame; the
VU1 worker). Heavy views need about 3.5 times less VU1 worker time for 30 fps. Code tuning gives a few percent
at a time. The step left is structural: VU1 programs that run as native code for a whole draw list (the approved
high-level VU1 graphics), or VU1 work spread over two cores.

## 14 Dec 2026: exact VU1 cleanups, and what 30 fps in TimeSplitters' heavy views would take

**The hottest loop** (1C70-1D6C, 32 pairs, a third of all VU1 pair executions with its twin at 36B0) is a
plain per-vertex program: transform, lighting, CLIP of a three-vertex strip window, DIV Q, ST*Q, FTOI. VuRec
makes 646 ARM instructions for it. About 120 are the dynamic FMAC stall checks at the block's entry, 50 are
operand clamps and 35 are stack spills. The VU math is under a third.

Exact changes (all on, each with a switch; PC lockstep 0 mismatches; Vita ARM lockstep 802,816 block runs, 0
mismatches):
- `vurec_split_vstore`: the pending FMAC write slots are cleared with 16-byte stores but read word by word, so
  field promotion left them out. Constant vector stores to such fields become four word stores.
- `vurec_phi_const`: a phi whose inputs are equal constants made in different blocks becomes that constant
  (CSE cannot join them: neither dominates the other).
- `vurec_finite_more`: clamps of values proven finite through phis, finite constants, MINI/MAX and VF0 are
  dropped (VF0 is never written: VUShared sends writes to it to a scratch register).
- `vurec_clamp_lane`: clamp(broadcast of a lane of x) becomes broadcast(clamp(x)), so one clamp of x serves its
  x, y, z and w broadcasts.

PC estimate: 38.69 to 37.10 ARM instructions per VU pair (-4.1%). Vita: neutral within noise (VU1jit
0.80-0.90 us per GS write on, 0.78-0.82 off, different views).

Tried and dropped: peeling region loops once so the loop copy sees its pipeline state. The loop header is
entered from five exits that leave different pending write masks (0 and F0000000 in a slot), so the stall
checks do not fold. A copy per entry state would be needed. An inexact build without any entry stall checks
put the ceiling at 6.7% of instructions.

**What 30 fps in heavy views would take** (v13d, gameplay from 150 s, 8 fps):
- VU1 worker: 53.5% VU1 programs; unpack, VIF commands, dispatch and kicks 37%; idle 9.4%. Even with VU1
  programs at no cost, the worker would allow about 2.4x.
- Emulation thread: about 90% busy at 8 fps (EE 25%, VU1sync wait 10%, VIF queue/relay 9+7.7%, GIF packed
  7.4%, DMA waits 6.7%). 30 fps also needs it about 2.6 times faster.
- A GPU path for VU1 vertex loops (the loop's math as a vertex shader, from the IR) would remove most of the
  VU1 program time and some of the unpack. It would not touch the emulation thread, which then limits.

Namco 56.4/56.7 fps, RE4 625 and SH2 306 game frames on the final build (616 and 307 before).

## 14 Dec 2026 (later): main thread vs GPU path in TimeSplitters' heavy views, measured

Heavy-view samples only (over 50k GS writes a frame, gameplay from 150 s; v13d, v14c, v15b, v15c):
- Threads: emulation 91-92%, VU1 worker 89-91%, GS 48-64%, VIF1 copier 56-58%.
- Emulation thread waits: on the VU1 worker 2-10% (VU1sync), at DMA starts 6.4-6.9% (EEioDmaW),
  on the GS thread 5.6-6.8%. Its own work is about 74%: EE code 28%, VIF1 feed ~22% (VIF 7, queue
  8.4, copy 5, wake 1.9), GIF relay ~13% (GIFpacked 7.8, VU1relay 5), IOP ~5%, JIT 3-5%.
- **EeRec (`eerec=1`) on TimeSplitters:** EE ms per game frame 28.8 against 29.7 at the same view
  load (v15c 69k, v15b 72k GS writes a frame): about 3%. Better EE code does not move this thread.
- **GPU path ceiling:** with the emulation thread's waits gone it could reach ~1.23x, ~11.7 fps. The
  GPU path also removes the GIF relay of the loops it covers. TimeSplitters' parallel vertex loops
  (1C70 family) are 30-45% of VU1 pair executions, so about 6% of the relay. Estimate: 9.5 to
  ~11.5 fps in heavy views, after weeks of work and without bit-exact pictures.
- Why the loops fit: 1C70 is per vertex apart from a three-vertex CLIP window (VF8/VF9, VI9/VI10)
  and one load pipelined into the next iteration, so iteration k can be recomputed from iterations
  k-2..k. VuRec's region IR keeps the FMAC/clip-flag rings and timing fields, so a translator would
  start from the instruction-level model of tools/vu_aot.py, not from the region IR.
