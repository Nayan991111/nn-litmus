"""
How much margin must a proof leave so that the alarm survives the chip?

The benchmark of Lutz et al. holds neural networks that watch a distillation
column. A network reads 50 readings of four sensors and has two outputs. It
raises the alarm when the second output is not smaller than the first. The
margin is the second output minus the first. A property names a region of
readings and says: if a law of the column is broken, the alarm is raised.

For every property and every network it belongs to, this program
  1. looks for a reading in the region that breaks the law without an alarm,
  2. otherwise bounds the margin over the whole region from below; a bound
     above zero proves the property,
  3. runs every proved property in several number formats and with several
     orders of addition, and compares the margin with double precision.

Usage: python3 check.py BENCHMARK_FOLDER RESULTS_FOLDER
"""
import csv, glob, gzip, hashlib, os, platform, re, struct, subprocess, sys, tempfile, time
from fractions import Fraction
from math import gcd
import numpy as np

SEED = 20261231
SAMPLES = 2000          # readings per region in step 1
WINDOWS = 200           # readings per proved property in step 3
HERE = os.path.dirname(os.path.abspath(__file__))

FIXED = ['double', 'single, 8 lanes', 'half, one by one', 'half, one by one, fused',
         'half, 8 lanes, fused', 'half, 32 lanes, fused', 'half, tree', 'half, sums in single']

NETWORKS = {'01': ['experiment01_4meas_LR1e-2', 'experiment01_4meas_doubled_LR0.5e-2'],
            'ABSMAX': ['experimentABSMAX_4meas_LR1e-2', 'experimentABSMAX_4meas_doubled_LR0.5e-2'],
            'MINMAX': ['experimentMINMAX_4meas_LR1e-2', 'experimentMINMAX_4meas_doubled_LR0.5e-2'],
            'UN': ['experimentUN_4meas_LR1e-2']}


# ---------------------------------------------------------------- networks

def fields(buf):
    """Yield (field number, value) of one protobuf message."""
    i = 0
    def varint(i):
        n = s = 0
        while True:
            c = buf[i]; i += 1
            n |= (c & 127) << s; s += 7
            if c < 128: return n, i
    while i < len(buf):
        key, i = varint(i)
        kind = key & 7
        if kind == 0: v, i = varint(i)
        elif kind == 1: v = buf[i:i + 8]; i += 8
        elif kind == 2: n, i = varint(i); v = buf[i:i + n]; i += n
        elif kind == 5: v = buf[i:i + 4]; i += 4
        else: raise ValueError('unknown wire type')
        yield key >> 3, v


def read_network(path):
    """Return the layers [(weights, bias)] of a fully connected ReLU network in ONNX."""
    graph = next(v for k, v in fields(open(path, 'rb').read()) if k == 7)
    tensors, ops = {}, []
    for k, v in fields(graph):
        if k == 1:
            node = list(fields(v))
            ops.append((next(x for f, x in node if f == 4).decode(),
                        [x.decode() for f, x in node if f == 1]))
        elif k == 5:
            t = list(fields(v))
            dims = [x for f, x in t if f == 1]
            if any(isinstance(d, (bytes, bytearray)) for d in dims): raise ValueError('packed dims')
            if next(x for f, x in t if f == 2) != 1: raise ValueError('weights are not single precision')
            raw = next(x for f, x in t if f == 9)
            tensors[next(x for f, x in t if f == 8).decode()] = np.frombuffer(raw, '<f4').reshape(dims)
    kinds = [o for o, _ in ops if o != 'Flatten']
    if kinds != ['Gemm', 'Relu'] * (len(kinds) // 2) + ['Gemm']: raise ValueError('unexpected layers')
    return [(tensors[i[1]], tensors[i[2]]) for o, i in ops if o == 'Gemm']


# -------------------------------------------------------------- properties

NUM = r'([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)'
VAR = r'X_(\d+)_(\d+)'


class Region:
    """A box of readings and the clauses of which at least one says that the law is broken."""

    def __init__(self, path):
        text = re.sub(r';[^\n]*', '', open(path).read())
        self.lo, self.hi = np.full(200, np.nan), np.full(200, np.nan)
        at = lambda a, b: int(a) * 50 + int(b)
        self.text_lo = {}
        for a, b, v in re.findall(r'\(assert\s+\(>=\s+' + VAR + r'\s+' + NUM + r'\s*\)\s*\)', text):
            self.lo[at(a, b)] = float(v); self.text_lo[at(a, b)] = v
        for a, b, v in re.findall(r'\(assert\s+\(<=\s+' + VAR + r'\s+' + NUM + r'\s*\)\s*\)', text):
            self.hi[at(a, b)] = float(v)
        body = text[text.index('(assert (or'):text.rindex('(assert')]
        # every clause has the form  ca * x[a] >= cb * x[b] + d
        self.clauses = []
        for m in re.finditer(r'\((>=|<=)\s+' + VAR + r'\s+(?:\(([+-])\s+' + VAR + r'\s+' + NUM + r'\)|' + NUM + r')', body):
            op, a, b, sign, c, d, v, w = m.groups()
            i = at(a, b)
            if c is not None: j, off = at(c, d), float(v) * (1 if sign == '+' else -1)
            else: j, off = i, float(w)
            cj = 1.0 if c is not None else 0.0
            self.clauses.append((1.0, i, cj, j, off) if op == '>=' else (-1.0, i, -cj, j, -off))
        for m in re.finditer(r'\(>=\s+\(\*\s+' + VAR + r'\s+' + NUM + r'\)\s+\(\+\s+\(\*\s+' + VAR + r'\s+' + NUM + r'\)\s+' + NUM + r'\)\)', body):
            a, b, ca, c, d, cb, off = m.groups()
            self.clauses.append((float(ca), at(a, b), float(cb), at(c, d), float(off)))
        if len(self.clauses) != body.count('(and') or np.isnan(self.lo).any() or np.isnan(self.hi).any():
            raise ValueError('could not read ' + os.path.basename(path))
        if re.sub(r'\s+', ' ', text[text.rindex('(assert'):]).strip() != '(assert (> Y_0 Y_1))':
            raise ValueError('unexpected output condition')

    def broken(self, x):
        out = np.zeros(len(x), bool)
        for ca, i, cb, j, d in self.clauses: out |= ca * x[:, i] >= cb * x[:, j] + d
        return out

    def empty(self):
        """True if no reading in the box can break the law."""
        lo, hi = self.lo, self.hi
        top = lambda c, i: c * (hi[i] if c > 0 else lo[i])
        bottom = lambda c, i: c * (lo[i] if c > 0 else hi[i])
        return not any(top(ca, i) >= (bottom(cb, j) if cb else 0.0) + d for ca, i, cb, j, d in self.clauses)

    def draw(self, rng, n, corners=False):
        width = self.hi - self.lo
        if not width.any(): return self.lo[None, :].copy()
        x = self.lo + width * rng.random((n, 200))
        if corners: x[:n // 2] = np.where(rng.random((n // 2, 200)) < 0.5, self.lo, self.hi)
        return x[self.broken(x)]


# ------------------------------------------------------------------- proof

def back(a, b, layers, bounds, lo, hi, k):
    """Lower bound of a * (layer k) + b over the box, by substitution back to the input."""
    for i in range(k, -1, -1):
        w, c = layers[i]
        b = b + a @ c
        a = a @ w
        if i == 0: break
        l, u = bounds[i - 1]
        mixed = (l < 0) & (u > 0)
        up = np.where(mixed, u / np.where(mixed, u - l, 1.0), (l >= 0).astype(float))
        low = np.where(mixed, (u > -l).astype(float), (l >= 0).astype(float))
        plus, minus = np.maximum(a, 0), np.minimum(a, 0)
        b = b + minus @ np.where(mixed, -up * l, 0.0)
        a = plus * low + minus * up
    return b + np.maximum(a, 0) @ lo + np.minimum(a, 0) @ hi


def proved_margin(layers, lo, hi):
    """Lower bound of the margin over the box, computed in double precision."""
    bounds = []
    for k in range(len(layers) - 1):
        eye = np.eye(len(layers[k][1])); zero = np.zeros(len(eye))
        bounds.append((back(eye, zero, layers, bounds, lo, hi, k), -back(-eye, zero, layers, bounds, lo, hi, k)))
    return float(back(np.array([[-1.0, 1.0]]), np.zeros(1), layers, bounds, lo, hi, len(layers) - 1)[0])


# --------------------------------------------------------------- computing

def margin(layers, x, dtype):
    h = x.astype(dtype)
    for i, (w, b) in enumerate(layers):
        h = h @ w.astype(dtype).T + b.astype(dtype)
        if i < len(layers) - 1: h = np.maximum(h, 0)
    return h[:, 1].astype(float) - h[:, 0].astype(float)


def exact_margin(layers, region):
    """Margin of a one-point region in exact rational arithmetic."""
    h = [Fraction(region.text_lo[i]) for i in range(200)]
    for i, (w, b) in enumerate(layers):
        den = 1
        for q in h: den = den * q.denominator // gcd(den, q.denominator)
        ints = [int(q * den) for q in h]
        scale = 1 << 80
        rows = [[int(Fraction(float(v)) * scale) for v in r] for r in w]
        if any(Fraction(int(Fraction(float(v)) * scale), scale) != Fraction(float(v)) for r in w for v in r):
            raise ValueError('scale too small')
        h = [Fraction(sum(p * q for p, q in zip(r, ints)), den * scale) + Fraction(float(c)) for r, c in zip(rows, b)]
        if i < len(layers) - 1: h = [max(q, Fraction(0)) for q in h]
    return h[1] - h[0]


def fixed_orders(tool, layers, x, tmp):
    """Margins from ways.c: the same network, one column per number format and order of addition."""
    net, inp, out = (os.path.join(tmp, n) for n in ('net', 'in', 'out'))
    with open(net, 'wb') as f:
        f.write(struct.pack('<i', len(layers)))
        for w, b in layers: f.write(struct.pack('<ii', *w.shape) + w.astype('<f4').tobytes() + b.astype('<f4').tobytes())
    with open(inp, 'wb') as f: f.write(struct.pack('<ii', *x.shape) + x.astype('<f8').tobytes())
    subprocess.run([tool, net, inp, out], check=True)
    return np.fromfile(out, '<f8').reshape(len(x), len(FIXED))


def one_at_a_time(layers, x):
    return np.concatenate([margin(layers, x[i:i + 1], np.float32) for i in range(len(x))])


LIBRARY = [('single, numpy, all together', lambda layers, x: margin(layers, x, np.float32)),
           ('single, numpy, one at a time', one_at_a_time)]


def machine():
    def out(*c):
        try: return subprocess.run(c, capture_output=True, text=True, check=True).stdout.strip().split('\n')[0]
        except Exception: return ''
    chip = out('sysctl', '-n', 'machdep.cpu.brand_string') or platform.processor() or platform.machine()
    system = 'macOS ' + platform.mac_ver()[0] if platform.mac_ver()[0] else platform.system()
    try: blas = np.show_config(mode='dicts')['Build Dependencies']['blas']['name']
    except Exception: blas = 'unknown'
    return '%s, %s, Python %s, numpy %s (%s), %s' % (chip, system, platform.python_version(), np.__version__, blas, out('cc', '--version'))


# -------------------------------------------------------------------- main

def main(bench, results):
    start = time.time()
    os.makedirs(results, exist_ok=True)
    tmp = tempfile.mkdtemp()
    tool = os.path.join(tmp, 'ways')
    native = (['-arch', 'arm64'] if platform.system() == 'Darwin' else
              ['-march=armv8.2-a+fp16'] if platform.machine() == 'aarch64' else ['-mavx512fp16', '-mavx512vl', '-mfma'])
    subprocess.run(['cc', '-O2', '-ffp-contract=off', '-fno-math-errno', *native, os.path.join(HERE, 'ways.c'), '-o', tool, '-lm'], check=True)

    nets = {n: read_network(os.path.join(bench, 'onnx-model', n + '.onnx')) for v in NETWORKS.values() for n in v}
    wide = {n: [(w.astype(float), b.astype(float)) for w, b in l] for n, l in nets.items()}
    # five files have a twin with the same content; the twins are named MinMax_*
    files, seen = [], set()
    for path in sorted(glob.glob(os.path.join(bench, 'VNNLIB', '*.vnnlib')),
                       key=lambda p: (os.path.basename(p).startswith('MinMax_'), p)):
        content = open(path, 'rb').read()
        if content not in seen: files.append(path)
        seen.add(content)
    files.sort(key=os.path.basename)

    rng = np.random.default_rng(SEED)
    rows, proved = [], []
    for path in files:
        name = os.path.basename(path)[:-7]
        kind = next(k for k in ('MINMAX', 'ABSMAX', 'UN', '01') if k in name)
        region = Region(path)
        for net in NETWORKS[kind]:
            if region.empty():
                rows.append((name, net, 'trivial', '', '', 0)); continue
            x = region.draw(rng, SAMPLES)
            m = margin(nets[net], x, np.float64) if len(x) else np.array([np.inf])
            if m.min() < 0:
                rows.append((name, net, 'refuted', '', m.min(), len(x))); continue
            p = proved_margin(wide[net], region.lo, region.hi)
            rows.append((name, net, 'proved' if p > 0 else 'open', p, m.min(), len(x)))
            if p > 0:
                if m.min() < p - 1e-9: raise SystemExit('a sampled margin lies below its bound: ' + name)
                proved.append((name, net, region, p))
    count = {s: sum(r[2] == s for r in rows) for s in ('trivial', 'refuted', 'proved', 'open')}

    names = FIXED + [n for n, _ in LIBRARY]
    per, raw = [], []
    for name, net, region, p in proved:
        x = region.draw(rng, WINDOWS, corners=True)
        m = np.column_stack([fixed_orders(tool, nets[net], x, tmp)] + [f(nets[net], x) for _, f in LIBRARY])
        per.append((name, net, p, len(x), np.abs(m - m[:, :1]).max(0), m.min(0), (m < 0).sum(0)))
        raw.append(m)
    everything = np.vstack(raw)
    change = np.array([r[4] for r in per]); proof = np.array([r[2] for r in per])[:, None]
    lost = np.array([r[6] for r in per]).sum(0)
    mark = hashlib.sha256(everything[:, :len(FIXED)].astype('<f8').tobytes()).hexdigest()[:16]

    with open(os.path.join(results, 'properties.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['property', 'network', 'status', 'proved margin', 'smallest sampled margin', 'readings'])
        for r in rows: w.writerow([r[0], r[1], r[2], *('%.6g' % v if v != '' else '' for v in r[3:5]), r[5]])
    with open(os.path.join(results, 'proved.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['property', 'network', 'proved margin', 'readings', 'way', 'largest change', 'smallest margin', 'alarms lost'])
        for r in per:
            for k, n in enumerate(names): w.writerow([r[0], r[1], '%.6g' % r[2], r[3], n, '%.6g' % r[4][k], '%.6g' % r[5][k], r[6][k]])
    with gzip.open(os.path.join(results, 'margins.csv.gz'), 'wt', newline='') as f:
        w = csv.writer(f); w.writerow(['property', 'network'] + names)
        for r, m in zip(per, raw):
            for line in m: w.writerow([r[0], r[1]] + ['%.9g' % v for v in line])

    small = min(range(len(per)), key=lambda i: per[i][2])
    name, net, region, p = proved[small]
    one = raw[small][0] if not (region.hi > region.lo).any() else None

    text = ['Machine: ' + machine(),
            '',
            '%d property files, %d networks, %d pairs' % (len(files), len(nets), len(rows)),
            '  %3d hold trivially: no reading in the region breaks the law' % count['trivial'],
            '  %3d refuted: a sampled reading breaks the law and raises no alarm' % count['refuted'],
            '  %3d proved: the margin has a positive lower bound' % count['proved'],
            '  %3d open' % count['open'],
            '',
            'The %d proved pairs, %d readings, compared with double precision:' % (len(per), len(everything)),
            '%-30s %14s %22s %12s' % ('way of computing', 'largest change', 'proofs with less margin', 'alarms lost')]
    for k, n in enumerate(names):
        if k: text.append('%-30s %14.2g %22d %12d' % (n, change[:, k].max(), (change[:, k:k + 1] >= proof).sum(), lost[k]))
    together, alone = names.index('single, numpy, all together'), names.index('single, numpy, one at a time')
    differ = everything[:, together] != everything[:, alone]
    text += ['', 'Same library, same format, one reading at a time or many together: %d of %d margins differ, by at most %.2g' %
             (differ.sum(), len(everything), np.abs(everything[:, together] - everything[:, alone]).max())]
    if one is not None:
        text += ['', 'The smallest proved margin: %s' % name, '  network %s, a single reading' % net,
                 '  %-30s %+.6f' % ('exact rational arithmetic', float(exact_margin(nets[net], region)))]
        text += ['  %-30s %+.6f  %s' % (n, one[k], 'alarm' if one[k] >= 0 else 'NO ALARM') for k, n in enumerate(names)]
    text += ['', 'Fingerprint of the %d fixed-order columns: %s' % (len(FIXED), mark)]
    open(os.path.join(results, 'summary.txt'), 'w').write('\n'.join(text) + '\n')
    print('\n'.join(text))
    print('Time: %.0f s' % (time.time() - start))
    for n in os.listdir(tmp): os.remove(os.path.join(tmp, n))
    os.rmdir(tmp)


if __name__ == '__main__':
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
