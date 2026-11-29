#!/usr/bin/env python3
"""ARM instructions the Vita's VU JIT makes per VU instruction pair, weighted by how often each block runs.

Usage: vu_block_report.py RUN_DIR [--dump /root/build-host/vu_arm_dump] [--top 40] [--extra ARGS]

RUN_DIR holds vublocks.txt (PC runner --vu-block-counts, best with --vu-no-loop-variant so loop
iterations are counted): each block's range, executions and the code it was made from (micro
memory changes as programs are uploaded, so the end-of-run snapshot is not used for the code).
Each block is compiled with the AArch32 code generator; its ARM instructions are counted from the
link entry (after the prolog's "sub sp, sp, #512") to the epilog, and split into kinds.
"""
import os, re, subprocess, sys, tempfile, collections

KINDS = [
    ('VF load/store', r'^(vld1|vst1|vldr|vstr|vldm|vstm)'),
    ('clamp', r'^vmin\.(u|s)32'),
    ('flags (NEON)', r'^(vceq|vclt|vcgt|vcge|vtbl|vpaddl|vsri|vbit|vbif|vbsl|vtst)'),
    ('vector math', r'^(vmul|vadd|vsub|vmla|vmls|vfma|vmax|vmin|vrecpe|vrsqrte|vcvt|vabs|vneg|vdup|vmov|vorr|vand|veor|vext|vrev|vzip|vuzp|vtrn|vshl|vshr|vqshl|vsli)'),
    ('context ld/st', r'^(ldr|str|ldrd|strd|ldm|stm|push|pop)'),
    ('address/consts', r'^(add|sub|movw|movt|mov|mvn)\b'),
    ('branch', r'^(b|bl|blx|bx|beq|bne|bgt|blt|bge|ble|bhi|bls|bcc|bcs|bpl|bmi)\b'),
]


def classify(text):
    for name, pattern in KINDS:
        if re.match(pattern, text):
            return name
    return 'other int'


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    run = args[0]
    dump = sys.argv[sys.argv.index('--dump') + 1] if '--dump' in sys.argv else '/root/build-host/vu_arm_dump'
    top = int(sys.argv[sys.argv.index('--top') + 1]) if '--top' in sys.argv else 40
    extra = sys.argv[sys.argv.index('--extra') + 1].split() if '--extra' in sys.argv else []
    blocks = []
    for line in open(os.path.join(run, 'vublocks.txt')).read().splitlines()[1:]:
        b, e, n, code = line.split()
        b, e, n = int(b, 16), int(e, 16), int(n)
        pairs = (e - b) // 8 + 1
        blocks.append((n * pairs, b, e, n, pairs, bytes.fromhex(code)))
    blocks.sort(reverse=True)
    total_pairs = sum(x[0] for x in blocks)
    kinds = collections.Counter()
    arm_total = pairs_total = 0.0
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for weight, b, e, n, pairs, code in blocks[:top]:
            out = os.path.join(tmp, 'b.bin')
            micro = os.path.join(tmp, 'm.bin')
            image = bytearray(0x4000)
            words = [int.from_bytes(code[i:i + 4], 'big') for i in range(0, len(code), 4)]  # printed as hex words
            for i, w in enumerate(words):
                image[b + i * 4:b + i * 4 + 4] = w.to_bytes(4, 'little')
            open(micro, 'wb').write(image)
            r = subprocess.run([dump, micro, '%X' % b, '%X' % e, '--out', out] + extra, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                rows.append((weight, b, e, n, pairs, None))
                continue
            dis = subprocess.run(['arm-linux-gnueabihf-objdump', '-D', '-b', 'binary', '-marm', out], capture_output=True, text=True).stdout
            text = [l.split('\t', 2)[2].strip() for l in dis.splitlines() if re.match(r'\s*[0-9a-f]+:\t[0-9a-f]{8} \t', l)]
            entry = next((i + 1 for i, t in enumerate(text) if t.startswith('sub\tsp, sp, #512')), 0)
            end = len(text)
            for i in range(len(text) - 1, entry, -1):
                if text[i].startswith('add\tsp, sp, #512'):
                    end = i
                    break
            body = text[entry:end]
            arm = len(body)
            for t in body:
                kinds[classify(t)] += n
            arm_total += arm * n
            pairs_total += weight
            rows.append((weight, b, e, n, pairs, arm))
    print('VU blocks: %d; the top %d hold %.1f%% of executed pairs' % (len(blocks), top, 100.0 * pairs_total / max(total_pairs, 1)))
    print('ARM instructions per VU pair (weighted, entry to epilog): %.2f' % (arm_total / max(pairs_total, 1)))
    allk = sum(kinds.values())
    for k, v in kinds.most_common():
        print('  %-16s %5.1f%%' % (k, 100.0 * v / allk))
    print('Heaviest blocks (share of pairs, range, executions, pairs, ARM, ARM per pair):')
    for weight, b, e, n, pairs, arm in rows[:15]:
        print('  %5.1f%%  %04X-%04X  %9d  %3d  %s' % (100.0 * weight / total_pairs, b, e, n, pairs,
                                                   ('%5d  %.1f' % (arm, arm / pairs)) if arm is not None else '    ?'))


if __name__ == '__main__':
    main()
