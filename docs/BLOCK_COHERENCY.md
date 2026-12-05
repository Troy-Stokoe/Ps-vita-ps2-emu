# Per-block render target coherency (design, 26 Nov 2026)

## Why

RE4 streams its textures and palettes every frame into GS memory that its post-processing render
targets also use (0x310000 512x512, 0x348000 128x512). Each transfer into a target that is still
GPU-dirty reads the target's rows back first. The rows then become stale and are uploaded again
when the target is used.

Measured with host `--readback-liveness` on the RE4 walk:
- Of the 610,176 GS blocks read back for transfers, 47% are never read before a transfer or
  another read-back overwrites them.
- Most of the rest are read only by the uploads into the target that follow.
- On the Vita this costs about 23 ms of read-backs and about 15 ms of uploads per game frame.

The row-range model is what causes this:
- A target holds one dirty rectangle and one stale row range.
- Read-back pixels must leave the dirty rectangle. The RGBA8 copy is lossy (alpha above 0x80
  saturates), so writing GPU pixels over newer GS bytes would corrupt them.
- So any transfer into the middle of a dirty target reads whole rows back, or even the whole
  rectangle.

## Model

Each target gets per-block flags. A block is one 256-byte GS block: 8x8 pixels for 32-bit
formats, 16x8 for 16-bit.

- **STALE:** GS memory is newer than the GPU copy for this block. A transfer wrote it while the
  target was dirty there. Read-backs must not write this block, and the GPU copy must be
  refreshed from GS memory before the target is drawn into or sampled.
- **CLEAN:** the block lies inside the dirty rectangle, but the GPU copy equals GS memory (it was
  refreshed from GS memory after being stale, and not drawn since). Read-backs must not write
  it back: a lossy round trip would corrupt transfer data such as palette alpha.

## Operations

1. **Transfer into a dirty target (BeginTransferWrite), different layout.**
   - For the GS blocks the transfer writes, find the target blocks holding those bytes (the
     same 256 bytes in the target's layout).
   - A block the transfer writes completely needs no read-back: mark it STALE after the transfer.
   - A block written partly is read back first (that block alone), then marked STALE.
   - Rows outside the touched blocks are not read back.
2. **Read-back (DownloadTarget):** blocks flagged STALE or CLEAN are skipped when writing
   pixels to GS memory.
3. **Before drawing into or sampling the target:** STALE blocks are uploaded from GS memory
   (GPU upload of small rectangles) and become CLEAN.
4. **Drawing (MarkTargetDirty):** blocks in the drawn rectangle lose CLEAN. STALE blocks were
   already resolved in step 3.
5. **Target removal, relayout, shrink, trim, pool:** resolve STALE blocks first (upload), then
   the existing logic runs. Downloads skip CLEAN blocks.
6. **A target that is not dirty where a transfer lands:** keeps the existing row logic
   (`validRows` cut or `MarkRowsStale`).

## Checks

- PC: screenshots identical over the RE4 walk with the toggle on and off. Read-back and upload
  pixel counts fall.
- Host test: a unit test of the block mapping (transfer GS block to target block), checked
  against GS_SURFACE per pixel.
- Vita: interleaved A/B; frame dumps.
- Toggle: `block_coherency` (off until verified).

## Status (26 Nov 2026): implemented behind `block_coherency` (off), not exact yet

Host `--block-coherency`; `--state-breaks` adds a read-back breakdown, and a block mapping self-check
is printed: 0 failures over the 32- and 16-bit layouts.

**First version** (block path only for transfers that are not whole pages):
- Screenshots identical over the RE4 walk.
- But the transfer read-backs only fell from 36.5M to 34.5M pixels: the big one came from
  whole-page transfers, which still went through the row path.

**With whole-page transfers too:**
- Transfer-triggered read-backs went to zero.
- Bugs found on the way:
  - texture cache invalidation was missing for partial-block read-backs
  - a pending block transfer could point to a target deleted by a state load
  - stale blocks were resolved inside a loop over m_targets (target removal there corrupted the
    heap: a crash in the EE thread's MPEG patcher)
- Still not exact:
  - shots 1 and 7 differed
  - after making flatten upload only stale blocks, 6 of 8 differed
  - the target lifecycle changes (0x310000 appears as 512x256 and 256x512 variants, with large
    FindTarget read-backs): the block flags interact with FindTarget's row-based decisions
    (validRows, stale rows, relayout refusal for flagged targets, the strip cover)

**Next, for exactness:**
- Trace the first frame that differs (frame dumps of every target around it).
- Compare the target list per flip with the toggle off and on (`--gs-diag`).
- Make FindTarget/RemoveTargetsOverlapping treat flagged targets as the row model would. For
  example, flatten instead of refusing relayout, so relayouts still happen.

With the toggle off the code is inert: no flags are ever set, and PC screenshots are identical.

## 5 Dec 2026: tried again for GXM read-backs, still not a win

- PC (RE4 state_b2, 600 frames, Vita's RE4 settings): screenshots identical on and off. Transfer
  read-backs (cause 5, 27.6M pixels) go to zero, but texture read-backs (cause 9) grow by the same 27.6M:
  a texture over the transferred pages also spans blocks the transfer did not write, so whole rows are read.
- Vita GXM: transfer read-backs gone, but target removal (cause 1) reads 100M pixels: flagged targets
  refuse relayout and are read whole. 4.02 fps against ~5.2 off.
- Block-granular reads at texture time (only the unflagged dirty blocks): not exact (1-5 per channel over
  RE4's post-processing area from frame 180). A row read-back also takes the rows out of the dirty
  rectangle (the lossy RGBA8 copy may not be written back again); block reads leave them dirty, and later
  decisions differ. Reverted.
- Carrying block flags through relayout: never reached on the PC; reverted with the rest.
- Kept: block read-backs merged into one read per run of neighbouring blocks; the 64 KB limit on the
  flagged-range check lifted (block mode only).
- What it needs: dirty state per block (not one rectangle) so a block read-back can leave the dirty set,
  and lazy ("ghost") copies of removed targets. A redesign of target state, not a fix.

## 5 Dec 2026 (second pass): per-block dirty state, still not a win; stays off

Added (all inert with the setting off):
- Texture-time block reads (ReadTextureBlocks): only the GS blocks a texture's texels use are read back. They
  become CLEAN, and TightenDirty shrinks the dirty rectangle to the blocks still dirty, so a block read-back
  leaves the dirty set as a row read-back does.
- Flagged targets relayout (CarryBlockFlags); shrink and trim keep their flags (CropBlockFlags) instead of
  flattening.
- Stale blocks resolved in one upload and one draw per target. TargetBlockOf by table.
- Counters (reads and uploads) on the host and in the Vita's gxm_diag.txt. With --state-breaks, read-back
  lines name the new target or texture that caused them.

Measured on the Vita (GXM, warm, interleaved, 100 s each):
- off: 5.05 fps; texture 87 ms/s, transfer 79 ms/s.
- on: 4.02-4.12 fps; texture 223 ms/s, transfer 122-126 ms/s.
- Read-backs, off then on: cause 5 71M -> 57K, but cause 1 0 -> 43M. Uploads (causes 4 and 11) go from
  28M to 64M each.

PC with the Vita's RE4 settings (note `--re4-skip-dof 176`, which earlier PC runs lacked):
- The same pattern as the Vita: cause 5 39.4M -> 31K, cause 1 0 -> 31.6M, uploads x3.
- Screenshots differ from off.
- The target lifecycle diverges. With blocks, 0x310000 lives as 256x512 (4 wide) instead of 512x256,
  and is read whole when 0x348000/4 256x256 replaces it. Neither partial relayout applies: it reaches
  past the new target.
- Without the skip-dof setting the screenshots were identical, and texture reads by block saved only 13%.
  The depth-of-field chain then dominates: a 32-bit target reused as 16 bit and sampled as PSMT8H,
  bytes that are really needed.

Conclusion: in RE4 the bytes deferred by blocks are used soon after (target removal, row uploads), so
block
tracking moves read-backs and adds uploads. The cause 5 read-back on the Vita (310000/8 512x256: a
transfer into rows 96-128 reads rows 0-256, because the dirty rectangle cannot have a hole) would need
holes in the row model, made safe against the lossy alpha round trip. That is the remaining lead.

## 5 Dec 2026 (third pass): holes in the dirty rectangle, cached read-back memory; both off

- **dirty_holes** (host `--dirty-holes`):
  - Rows read back (or overwritten) from the middle of a dirty rectangle become a hole that later
    read-backs skip, instead of reading the whole rectangle.
  - The hole is flattened before relayout, shrink and trim.
  - Exact on the PC with the Vita's RE4 settings, but no saving: 54.3M -> 57.3M read-back pixels over
    600 frames. RE4's transfers touch every row of 0x310000 during a frame, and the target is relaid
    out to 512 rows between them, so band-by-band reads add up to more than one whole read.
  - Carrying the hole through relayout as stale rows was worse (81M) and not exact (shot 9). Removed.
- **gxm_readback_cached** (Vita):
  - A target the CPU reads back moves to cached LPDDR (sceKernelSyncVMDomain before each read)
    instead of being read uncached at ~170 MB/s.
  - Interleaved warm runs: off 5.36 fps, on 5.35 and 5.08; GXM transfer time rose (about 81 to 100 ms/s).
  - The GPU draws into LPDDR targets more slowly, and the sync adds cost. No win.
- Note: the first run after a new EBOOT (after a 40 s warm-up) is ~1 fps slower; compare later runs only.

Where GXM read-backs stand: in RE4 the bytes read back are needed, and deferring them (blocks, holes)
moves the work rather than removing it. Making each read cheaper (cached memory) did not help either.
