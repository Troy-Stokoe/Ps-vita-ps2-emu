#!/usr/bin/env python3
"""Share of a game's EE samples in code that uses VU0 macro mode (COP2), from a Vita run.

Usage: ee_vu0_share.py RUN_DIR

Reads eehot.txt (32-byte buckets weighted by samples) and eeram.bin. A bucket counts as VU0
code when one of its 8 instructions is a COP2 macro instruction (VU0 arithmetic and the other
VCALLMS-free COP2 operations) or LQC2/SQC2. Also counts the FMAC instructions (the ones that set
the MAC and sticky flags) per sample share, to size work on their flag updates.
"""
import os, struct, sys


def is_fmac(op):
    if (op >> 26) != 0x12 or not ((op >> 21) & 0x10):
        return False
    funct = op & 0x3F
    if funct < 0x3C:
        return funct <= 0x0F or 0x18 <= funct <= 0x1C or funct == 0x1E or 0x20 <= funct <= 0x2A or funct in (0x2C, 0x2D, 0x2E)
    f2 = (((op >> 6) & 0x1F) << 2) | (op & 3)
    return f2 <= 0x0F or 0x18 <= f2 <= 0x1C or f2 == 0x1E or 0x20 <= f2 <= 0x2A or f2 in (0x2C, 0x2D, 0x2E)


def main():
    run = sys.argv[1]
    ram = open(os.path.join(run, 'eeram.bin'), 'rb').read()
    total = vu0 = fmac_weight = 0.0
    for line in open(os.path.join(run, 'eehot.txt')).read().splitlines()[1:]:
        p = line.split()
        if len(p) < 2 or not p[1].endswith('%'):
            continue
        a, w = int(p[0], 16), float(p[1].rstrip('%'))
        total += w
        if a < 0x100000 or a + 32 > len(ram):
            continue
        ops = struct.unpack_from('<8I', ram, a)
        cop2 = [op for op in ops if (op >> 26) in (0x12, 0x36, 0x3E)]
        if cop2:
            vu0 += w
            fmac_weight += w * sum(1 for op in ops if is_fmac(op)) / 8.0
    print('EE samples: %.1f%% listed; in buckets with VU0 macro code: %.1f%%; FMAC instructions weighted: %.2f%% of the instruction slots' % (total, vu0, fmac_weight))


if __name__ == '__main__':
    main()
