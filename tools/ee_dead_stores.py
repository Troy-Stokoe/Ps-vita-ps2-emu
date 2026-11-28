#!/usr/bin/env python3
"""Guest register stores at EE block ends that a cross-block liveness pass could drop (an estimate).

Usage: ee_dead_stores.py RUN_DIR [--dump /root/build-host/jit_arm_dump] [--top 200] [--depth 8]

For each hot block (eehot.txt, as jit_arm_report.py finds them) the Vita's ARM code is compiled on
the PC and its stores of guest GPR context slots counted (as jit_reg_traffic.py does). Separately the
MIPS code is decoded and each GPR's liveness at the block's exit is computed by following the static
successors (branch targets, fall-through, j/jal targets) up to --depth blocks. Anything not known
statically counts as reading every register: jr/jalr, syscall/break/eret, COP0, unknown
instructions, the end of the search. A store is counted as removable when its register is written in
the block and dead on every path out of it. Weighted by the block's share of EE samples.

This is an upper bound for what a JIT pass using the same rules would save; it ignores that some
stores are on cold slow paths.
"""
import os, re, struct, subprocess, sys, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jit_arm_report as jr

NAMES = ['zero', 'at', 'v0', 'v1', 'a0', 'a1', 'a2', 'a3', 't0', 't1', 't2', 't3', 't4', 't5', 't6', 't7',
         's0', 's1', 's2', 's3', 's4', 's5', 's6', 's7', 't8', 't9', 'k0', 'k1', 'gp', 'sp', 'fp', 'ra']
ALL = (1 << 32) - 2  # every register but zero


def bit(r):
    return 0 if r == 0 else (1 << r)


def decode(op):
    """(uses, defs, kind) for one EE instruction. kind: None, 'branch', 'jump', 'jal', 'jr', 'jalr', 'stop'.
    Unknown or system instructions use every register (kind 'stop')."""
    top = op >> 26
    rs, rt, rd = (op >> 21) & 31, (op >> 16) & 31, (op >> 11) & 31
    f = op & 63
    if top == 0x00:  # SPECIAL
        if f in (0x00, 0x02, 0x03, 0x38, 0x3A, 0x3B, 0x3C, 0x3E, 0x3F):  # shifts by sa
            return bit(rt), bit(rd), None
        if f in (0x04, 0x06, 0x07, 0x14, 0x16, 0x17):  # shifts by register
            return bit(rt) | bit(rs), bit(rd), None
        if f == 0x08:
            return bit(rs), 0, 'jr'
        if f == 0x09:
            return bit(rs), bit(rd), 'jalr'
        if f in (0x0A, 0x0B):  # movz/movn: rd kept when the condition fails
            return bit(rs) | bit(rt) | bit(rd), bit(rd), None
        if f in (0x0C, 0x0D):
            return ALL, 0, 'stop'
        if f == 0x0F:  # sync
            return 0, 0, None
        if f in (0x10, 0x12):  # mfhi/mflo (HI/LO are not GPRs)
            return 0, bit(rd), None
        if f in (0x11, 0x13):
            return bit(rs), 0, None
        if f in (0x18, 0x19):  # mult(u): EE writes rd too
            return bit(rs) | bit(rt), bit(rd), None
        if f in (0x1A, 0x1B):
            return bit(rs) | bit(rt), 0, None
        if f in (0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x2A, 0x2B, 0x2C, 0x2D, 0x2E, 0x2F):
            return bit(rs) | bit(rt), bit(rd), None
        if f in (0x28, 0x29):  # mfsa/mtsa
            return (bit(rs) if f == 0x29 else 0), (bit(rd) if f == 0x28 else 0), None
        return ALL, 0, 'stop'
    if top == 0x01:  # REGIMM
        if rt in (0x00, 0x01, 0x02, 0x03):
            return bit(rs), 0, 'branch'
        if rt in (0x10, 0x11, 0x12, 0x13):  # bltzal/bgezal(l): ra written
            return bit(rs), bit(31), 'branch'
        return ALL, 0, 'stop'
    if top == 0x02:
        return 0, 0, 'jump'
    if top == 0x03:
        return 0, bit(31), 'jal'
    if top in (0x04, 0x05, 0x14, 0x15):
        return bit(rs) | bit(rt), 0, 'branch'
    if top in (0x06, 0x07, 0x16, 0x17):
        return bit(rs), 0, 'branch'
    if top in (0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x18, 0x19):
        return bit(rs), bit(rt), None
    if top == 0x0F:  # lui
        return 0, bit(rt), None
    if top in (0x20, 0x21, 0x23, 0x24, 0x25, 0x27, 0x37, 0x1E):  # loads (lq 0x1E)
        return bit(rs), bit(rt), None
    if top in (0x1A, 0x1B, 0x22, 0x26):  # ldl/ldr/lwl/lwr merge into rt
        return bit(rs) | bit(rt), bit(rt), None
    if top in (0x28, 0x29, 0x2B, 0x3F, 0x1F, 0x2A, 0x2E, 0x2C, 0x2D):  # stores (sq 0x1F)
        return bit(rs) | bit(rt), 0, None
    if top in (0x31, 0x36, 0x39, 0x3E):  # lwc1/lqc2/swc1/sqc2: base only
        return bit(rs), 0, None
    if top == 0x2F:  # cache
        return bit(rs), 0, None
    if top == 0x33:  # pref
        return bit(rs), 0, None
    if top == 0x11:  # COP1
        fmt = (op >> 21) & 31
        if fmt in (0x00, 0x02):  # mfc1/cfc1
            return 0, bit(rt), None
        if fmt in (0x04, 0x06):  # mtc1/ctc1
            return bit(rt), 0, None
        if fmt == 0x08:  # bc1
            return 0, 0, 'branch'
        return 0, 0, None  # arithmetic on FPU registers
    if top == 0x12:  # COP2 (VU0 macro)
        fmt = (op >> 21) & 31
        if fmt in (0x01, 0x02):  # qmfc2/cfc2
            return 0, bit(rt), None
        if fmt in (0x05, 0x06):  # qmtc2/ctc2
            return bit(rt), 0, None
        if fmt == 0x08:  # bc2
            return 0, 0, 'branch'
        if fmt & 0x10:  # VU0 arithmetic (VCALLMS included): no GPRs
            return 0, 0, None
        return ALL, 0, 'stop'
    if top == 0x1C:  # MMI: most read rs, rt and write rd
        if f in (0x00, 0x01, 0x04, 0x08, 0x09, 0x10, 0x11, 0x12, 0x13, 0x18, 0x19, 0x1A, 0x1B, 0x20, 0x21, 0x28, 0x29, 0x30, 0x31, 0x34, 0x36, 0x3C, 0x3E, 0x3F):
            uses = bit(rs) | bit(rt)
            if f in (0x00, 0x01, 0x20, 0x21):  # madd(u)(1): also HI/LO (not GPRs)
                pass
            if f in (0x11, 0x13):  # mthi1/mtlo1
                return bit(rs), 0, None
            if f in (0x10, 0x12):  # mfhi1/mflo1
                return 0, bit(rd), None
            return uses, bit(rd), None
        return ALL, 0, 'stop'
    return ALL, 0, 'stop'


class Code:
    def __init__(self, ram):
        self.ram = ram

    def word(self, a):
        if a < 0 or a + 4 > len(self.ram):
            return None
        return struct.unpack_from('<I', self.ram, a)[0]

    def block(self, start):
        """Instructions from start to the delay slot of the first branch (max 256): list of (uses, defs, kind),
        and the exits (list of addresses, None for an unknown one)."""
        insts = []
        a = start
        for _ in range(256):
            op = self.word(a)
            if op is None:
                return insts, [None]
            u, d, k = decode(op)
            insts.append((u, d, k))
            if k == 'stop':
                return insts, [None]
            if k in ('branch', 'jump', 'jal', 'jr', 'jalr'):
                ds = self.word(a + 4)
                if ds is None:
                    return insts, [None]
                insts.append(decode(ds))
                top = op >> 26
                if k == 'branch':
                    off = op & 0xFFFF
                    if off & 0x8000:
                        off -= 0x10000
                    return insts, [a + 4 + off * 4, a + 8]
                if k in ('jump', 'jal'):
                    return insts, [((a + 4) & 0xF0000000) | ((op & 0x03FFFFFF) << 2)]
                return insts, [None]
            a += 4
        return insts, [a]


def live_in(code, start, depth, memo):
    """Registers that may be read before being written from start on."""
    key = (start, depth)
    if key in memo:
        return memo[key]
    memo[key] = ALL  # recursion guard: loops are conservative
    if start is None or depth == 0:
        return ALL
    insts, exits = code.block(start)
    live = 0
    for e in exits:
        live |= live_in(code, e, depth - 1, memo) if e is not None else ALL
    for u, d, k in reversed(insts):
        live = (live & ~d) | u
    memo[key] = live
    return live


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run = args[0]
    dump = sys.argv[sys.argv.index('--dump') + 1] if '--dump' in sys.argv else '/root/build-host/jit_arm_dump'
    top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 200
    depth = int(sys.argv[sys.argv.index('--depth') + 1]) if '--depth' in sys.argv else 8
    ram = open(os.path.join(run, 'eeram.bin'), 'rb').read()
    lines = open(os.path.join(run, 'eehot.txt')).read().splitlines()[1:]
    buckets = []
    for l in lines[:top]:
        p = l.split()
        if len(p) < 2 or not p[1].endswith('%'):
            continue
        a = int(p[0], 16)
        if 0x100000 <= a < len(ram):
            buckets.append((a, float(p[1].rstrip('%'))))
    targets = jr.branch_targets(ram)
    starts = collections.OrderedDict()
    for a, w in buckets:
        s = jr.block_start(ram, a, targets)
        starts[s] = starts.get(s, 0) + w
    code = Code(ram)
    memo = {}
    stores_all = stores_dead = 0.0
    by_reg = collections.Counter()
    total_weight = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([dump, os.path.join(run, 'eeram.bin')] + ['%X' % s for s in starts] + ['--out', tmp], capture_output=True, text=True)
        for s, w in starts.items():
            path = os.path.join(tmp, '%08X.bin' % s)
            if not os.path.exists(path):
                continue
            dis = subprocess.run(['arm-linux-gnueabihf-objdump', '-D', '-b', 'binary', '-marm', path], capture_output=True, text=True).stdout
            text = [l.split('\t', 2)[2].strip() for l in dis.splitlines() if re.match(r'\s*[0-9a-f]+:\t[0-9a-f]{8} \t', l)]
            entry = next((i + 1 for i, t in enumerate(text) if t.startswith('sub\tsp, sp, #512')), 0)
            insts, exits = code.block(s)
            written = 0
            for u, d, k in insts:
                written |= d
            live_out = 0
            for e in exits:
                live_out |= live_in(code, e, depth, memo) if e is not None else ALL
            dead = written & ~live_out
            total_weight += w
            for t in text[entry:]:
                m = re.match(r'(str|strd)\t[^,]+(?:, [^,]+)?, \[fp, #(\d+)\]', t)
                if not m:
                    continue
                offset = int(m.group(2))
                if 16 <= offset < 16 + 32 * 16:
                    reg = (offset - 16) // 16
                    stores_all += w
                    if dead & bit(reg):
                        stores_dead += w
                        by_reg[reg] += w
    scale = 100.0 / total_weight if total_weight else 0
    print('hot blocks: %d, %.1f%% of EE samples; successor depth %d' % (len(starts), total_weight, depth))
    print('guest register stores in their code: %.1f (weighted), dead at every exit: %.1f (%.0f%%)' %
          (stores_all * scale, stores_dead * scale, 100.0 * stores_dead / max(stores_all, 1e-9)))
    print('dead stores by register: ' + ', '.join('%s %.1f' % (NAMES[r], v * scale) for r, v in by_reg.most_common(10)))


if __name__ == '__main__':
    main()
