#!/usr/bin/env python3
# Checks hot/cold split JIT code (split_cold=1): compiles EE blocks with
# jit_arm_dump --split-cold, which writes each block's hot part, a 128 KB gap and
# its cold part, the branches the code generator recorded as crossing the split
# re-encoded for that gap. Any other PC-relative reference that crosses the
# split (a branch, a literal load, an add/sub of pc, a ldr pc link exit) then
# points into the gap or outside the code, and is reported.
#
# Usage: jit_split_check.py eeram.bin [ADDRESS...]   (no address: every branch
#   target in RAM, as jit_arm_report.branch_targets finds them)
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jit_arm_report as J

DUMP = os.environ.get('JIT_ARM_DUMP', '/root/build-host/jit_arm_dump')
OBJDUMP = os.environ.get('OBJDUMP', 'arm-linux-gnueabihf-objdump')
GAP = 0x20000

LINE = re.compile(r'^\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)$')


def disassemble(path, start, stop):
    out = subprocess.run([OBJDUMP, '-D', '-b', 'binary', '-marm', '--start-address=%d' % start, '--stop-address=%d' % stop, path],
                         capture_output=True, text=True).stdout
    for line in out.splitlines():
        m = LINE.match(line)
        if m: yield int(m.group(1), 16), int(m.group(2), 16), m.group(3), m.group(4)


def targets(address, word, mnemonic, operands):
    """PC-relative targets of one instruction (data words may decode as anything)."""
    if (word >> 28) == 0xF: return []
    if ((word >> 25) & 7) == 5: #b/bl
        offset = word & 0xFFFFFF
        if offset & 0x800000: offset -= 0x1000000
        return [address + 8 + offset * 4]
    m = re.search(r'[;@]\s*0x([0-9a-f]+)', operands)
    if m and '[pc' in operands: return [int(m.group(1), 16)]
    if '[pc' in operands: #ldr pc, [pc, #-4] etc.
        m = re.search(r'\[pc(?:, #(-?\d+))?\]', operands)
        if m: return [address + 8 + int(m.group(1) or 0)]
    m = re.match(r'(add|sub)\S*\s+\w+, pc, #(\d+)', mnemonic + ' ' + operands)
    if m:
        imm = int(m.group(2))
        return [address + 8 + (imm if m.group(1) == 'add' else -imm)]
    return []


def check(out, name, s, size):
    """Problems in one split block: PC-relative targets in the gap or outside the code."""
    found = []
    path = os.path.join(out, name + '.bin')
    end = size + GAP
    for start, stop in ((0, s), (s + GAP, end)):
        data = set() #link words (after ldr pc, [pc, #-4]): data, not code
        for address, word, mnemonic, operands in disassemble(path, start, stop):
            if address in data: continue
            if word == 0xE51FF004: data.add(address + 4)
            for target in targets(address, word, mnemonic, operands):
                if (s <= target < s + GAP) or target < 0 or target >= end:
                    found.append('%s +%X: %08X %s %s -> %X (split %X)' % (name, address, word, mnemonic, operands, target, s))
    return found


def main():
    ram_path = sys.argv[1]
    addresses = [a for a in sys.argv[2:]]
    if not addresses:
        ram = open(ram_path, 'rb').read()
        addresses = ['%X' % a for a in sorted(J.branch_targets(ram))]
    out = tempfile.mkdtemp(prefix='split_')
    blocks = split = crossings = 0
    hot_bytes = cold_bytes = 0
    problems = []
    jobs = []
    pool = ThreadPoolExecutor(os.cpu_count() or 4)
    for k in range(0, len(addresses), 3000):
        r = subprocess.run([DUMP, ram_path] + addresses[k:k + 3000] + ['--out', out, '--split-cold'], capture_output=True, text=True)
        if r.returncode:
            print('jit_arm_dump failed:', r.stderr[-500:]); return 1
        for line in r.stdout.splitlines():
            f = line.split()
            blocks += 1
            size = int(f[3])
            if len(f) < 8 or f[4] != 'split':
                hot_bytes += size
                continue
            split += 1
            s = int(f[5])
            crossings += int(f[7])
            hot_bytes += s
            cold_bytes += size - s
            jobs.append((f[0], s, size))
        for found in pool.map(lambda job: check(out, *job), jobs): problems += found
        jobs = []
        subprocess.run('rm -f %s/*.bin' % out, shell=True)
    print('blocks %d, split %d, crossing branches %d, hot bytes %d, cold bytes %d (%.1f%% cold)' %
          (blocks, split, crossings, hot_bytes, cold_bytes, 100.0 * cold_bytes / max(1, hot_bytes + cold_bytes)))
    print('problems', len(problems))
    words = {}
    for p in problems:
        w = p.split(': ')[1].split()[0]
        words[w] = words.get(w, 0) + 1
    print('by word:', sorted(words.items(), key=lambda x: -x[1])[:10])
    for p in problems[:40]: print(' ', p)
    subprocess.run(['rm', '-rf', out])
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
