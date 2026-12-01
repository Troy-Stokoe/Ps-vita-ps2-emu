#!/usr/bin/env python3
"""EeRec groundwork: a game's hot EE blocks through eerec_dump (VuRec's converter).

Usage: eerec_report.py RUN_DIR [--dump /root/build-host/eerec_dump] [--top 200] [--print N]

Takes a Vita run's eehot.txt and eeram.bin, finds the block around each hot bucket as
jit_arm_report.py does, and runs eerec_dump on them weighted by their sample shares.
"""
import os, subprocess, sys, collections

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jit_arm_report import branch_targets, block_start


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run = args[0]
    dump = sys.argv[sys.argv.index('--dump') + 1] if '--dump' in sys.argv else '/root/build-host/eerec_dump'
    top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 200
    extra = ['--vu0-macro-flags']
    if '--print' in sys.argv:
        extra += ['--print', sys.argv[sys.argv.index('--print') + 1]]
    ram = open(os.path.join(run, 'eeram.bin'), 'rb').read()
    lines = open(os.path.join(run, 'eehot.txt')).read().splitlines()[1:]
    targets = branch_targets(ram)
    starts = collections.OrderedDict()
    for l in lines[:top]:
        p = l.split()
        a = int(p[0], 16)
        if a < 0x100000 or a >= len(ram):
            continue
        s = block_start(ram, a, targets)
        starts[s] = starts.get(s, 0) + float(p[1].rstrip('%'))
    cmd = [dump, os.path.join(run, 'eeram.bin')] + ['%X:%.3f' % (s, w) for s, w in starts.items()] + extra
    sys.stdout.write(subprocess.run(cmd, capture_output=True, text=True).stdout)


if __name__ == '__main__':
    main()
