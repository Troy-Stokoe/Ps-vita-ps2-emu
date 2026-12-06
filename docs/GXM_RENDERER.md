# Native GXM renderer (plan, 1 Dec 2026)

Goal set by the user on 1 Dec 2026: replace vitaGL with a renderer written directly against GXM, the
Vita's GPU API, for every game (general purpose).

## Why

The GS renderer (`src/gs/hw/GSH_Hardware.cpp`, ~6,300 lines, ~615 GL calls) and the UI (`src/ui/Gfx.cpp`)
draw through vitaGL, an OpenGL layer over GXM. Every draw, state change and upload pays for GL state
tracking, vertex copies into vitaGL's pools and its own command building.

RE4's GS thread (EC13, 1 Dec, ms a game frame; 147 busy, 44 idle):

| Inside vitaGL | ms | Partly vitaGL | ms |
|---|---|---|---|
| glDrawWorld (world and skinning slot draws) | 11 | download (read-backs: GPU sync, copies) | 9 |
| glDraw (generic batches) | 6 | flush (batches handed to GL) | 7 |
| glDrawRet (retained world draws) | 5 | texture (binding, uploads) | 6 |
| | | state (GL state) | 5 |
| | | tgtAlloc, upload | 8 |

About 22 ms is inside vitaGL's draw calls and another ~25-35 goes partly through it. The rest of the
thread (feedWrite 16, worldRet 13, registers 10, skinLoop 8, worldVerts 8, ...) is our own code and
does not change. Expected: 20-35 ms off RE4's GS thread; SH2's GS thread is not its limit today.

## Constraints

- One GXM context per process: vitaGL and our GXM code cannot both own it, and vitaGL's scene handling
  is closed (prebuilt library). The GXM renderer takes over everything: GS renderer, UI, display.
- Host tests (Mesa) keep working: the renderer talks to a small GPU API with two implementations, GL
  (vitaGL on the Vita, Mesa on the PC) and GXM (Vita). `gpu=gl|gxm` picks one; GL stays as the fallback
  and the reference for pixel comparisons.
- Shaders: Cg compiled on the device by SceShaccCg (as vitaGL does: libshacccg.suprx, already needed),
  GXP binaries cached on ux0.
- Exactness: the same pictures as the GL path (frame dumps compared on the Vita), except where the GL
  path itself was a vitaGL approximation.

## Stages

0. **GXM core and self test** (`gxm_selftest=1`, run instead of the emulator): device init, memory
   (CDRAM/LPDDR blocks mapped for the GPU), display queue, render targets with depth, scenes, fences
   (read-backs), shader compile and cache, shader patcher, per-frame ring buffers for vertices and
   uniforms, textures. Check: render known triangles into a target, read back, compare pixels. Measure:
   cost per draw against vitaGL for the same batches.
1. **GPU API with the GL implementation**: `src/gpu/Gpu.h` (targets, textures, buffers, programs,
   pipeline state, draws, copies, read-backs); GSH_Hardware and Gfx ported to it with no change in
   behaviour (PC screenshots and Vita frame dumps identical).
2. **GXM implementation of the API**: shaders rewritten in Cg; fixed-function paths become shaders;
   pixel comparisons against GL on the Vita.
3. **Use what GXM allows**: vertices written straight into GPU-visible memory (no copies), read-backs
   waited on with fences only when needed, fewer scene breaks, textures uploaded in place.
4. **Measure** RE4 and SH2, then switch the default.

## Stage 0 result (1 Dec 2026): GXM core on the Vita

`src/gpu/GxmCore.cpp`; `ux0:data/VitaPS2/gxm_selftest.txt` holding `gxm` or `gl` runs one side at start-up
(GXM can be initialised once per process: vitaGL after our own GXM crashes), result in
`gxm_selftest_result.txt`.

- Device, rings, shader patcher: 79 ms. Cg compiled on the device by SceShaccCg: 0.47 s for a vertex and a
  fragment shader (cache the GXP binaries).
- Pixels: a grey quad and two triangles into a 512x512 target read back exactly.
- **Cost per draw** (2000 batches of 64 vertices, uniforms and stream set per draw, one scene):

| | CPU a draw | GPU after submission |
|---|---|---|
| Native GXM | 1.15 us (2.3 ms in all) | 8.5 ms |
| vitaGL (same draws, GLSL program, client arrays) | 5.66 us (11.3 ms in all) | 8.5 ms |

  The GXM side writes its vertices once into GPU memory beforehand; vitaGL copies them per draw, which a
  native renderer also avoids by writing vertices straight into GPU-visible memory. RE4's ~22 ms inside
  vitaGL's draw calls is about 4,000 draws a frame at vitaGL's cost: native, ~4-5 ms.

## Fix (6 Dec 2026): the screen was upside down

The device mapped clip-space y = -1 to memory row 0 for every target. That is right for the PS2
render targets, which follow GL's convention (window y up, the GS renderer's projection made for it),
but not for the screen. On the screen, GL puts y = +1 at the top, and the UI's quads (the game's
picture among them) draw for GL. So everything shown under GXM was upside down, including the menus.
Probably since the UI moved onto the GPU API (1 Dec). Frame dumps read the targets, so they never
showed it.
- `SetViewportState` now flips the viewport when the screen is bound.
- Vita screenshots in RE4 gameplay are upright.
