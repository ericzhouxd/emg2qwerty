"""CPU validation replay for the two archived epoch-39 checkpoints."""
import io, pickle, pickletools, zipfile, glob, collections, json, string, mmap, sys
import numpy as np
from scipy.fft import rfft
from scipy.special import expit, softmax
from numpy.lib.stride_tricks import sliding_window_view as slide
import argparse, hashlib, struct
from pathlib import Path
parser = argparse.ArgumentParser(description='Replay validation for subject 89335547.')
parser.add_argument('model', choices=['conformer', 'bilstm'])
parser.add_argument('mode', choices=['windows', 'unpadded', 'matched', 'full', 'beam-input'])
parser.add_argument('--checkpoint', required=True, type=Path)
parser.add_argument('--session', required=True, type=Path)
parser.add_argument('--beam-output', type=Path)
args = parser.parse_args()
is_lstm = args.model == 'bilstm'
if args.mode == 'beam-input' and (is_lstm or args.beam_output is None):
    parser.error('beam-input requires conformer and --beam-output')

def verify(path, expected):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {path}: {digest.hexdigest()}')
verify(args.session, 'd964ab9c7b265b9cb3ccee03cb5aa26a2558cbc3ccfe1d5e9c94536637e301b2')
verify(args.checkpoint, '3d92925e0fc40559cb8fed7bdbd49c06ea6725cef08c3129a2890a18bddc9fb5' if is_lstm else '842d29c0fee566fc5541191c1bbc33b8dbe628077fdd17532f9ad9594db1268d')
z = zipfile.ZipFile(args.checkpoint)
prefix = next((n[:-8] for n in z.namelist() if n.endswith('data.pkl')))
d = z.read(prefix + 'data.pkl')
ops = list(pickletools.genops(d))
idx = next((i for i, x in enumerate(ops) if x[1] == ('model.4.bias' if is_lstm else 'readout.bias')))
end = next((p for op, y, p in ops[idx:] if op.name == 'SETITEMS'))

def rebuild(storage, off, shape, stride, *unused):
    return np.ndarray(shape, dtype=storage.dtype, buffer=storage, offset=off * storage.itemsize, strides=tuple((i * storage.itemsize for i in stride)))

class U(pickle.Unpickler):

    def find_class(self, m, n):
        return {('collections', 'OrderedDict'): collections.OrderedDict, ('torch._utils', '_rebuild_tensor_v2'): rebuild, ('torch', 'FloatStorage'): np.float32, ('torch', 'LongStorage'): np.int64}[m, n]

    def persistent_load(self, p):
        return np.frombuffer(z.read(prefix + 'data/' + p[2]), p[1])
w = U(io.BytesIO(d[:end + 1] + b'.')).load()

def lin(x, k):
    W = w[k + '.weight']
    return x @ W.reshape(W.shape[:2]).T + w[k + '.bias']

def ln(x, k):
    y = x - x.mean(-1, keepdims=True)
    return y / np.sqrt((y * y).mean(-1, keepdims=True) + 1e-05) * w[k + '.weight'] + w[k + '.bias']

def bn(x, k):
    return (x - w[k + '.running_mean']) / np.sqrt(w[k + '.running_var'] + 1e-05) * w[k + '.weight'] + w[k + '.bias']

def silu(x):
    return x * expit(x)

def ffn(x, k):
    return lin(silu(lin(ln(x, k + '0'), k + '1')), k + '4')

def encoder(x):
    for j in range(4):
        k = 'encoder.conformer_layers.' + str(j) + '.'
        x = x + 0.5 * ffn(x, k + 'ffn1.sequential.')
        y = ln(x, k + 'self_attn_layer_norm') @ w[k + 'self_attn.in_proj_weight'].T + w[k + 'self_attn.in_proj_bias']
        q, kk, v = y.reshape(len(x), 3, 4, 52).transpose(1, 2, 0, 3)
        a = softmax(q @ kk.transpose(0, 2, 1) / np.sqrt(np.float32(52)), axis=-1) @ v
        x = x + lin(a.transpose(1, 0, 2).reshape(len(x), 208), k + 'self_attn.out_proj')
        c = k + 'conv_module.sequential.'
        a, b = np.split(lin(ln(x, k + 'conv_module.layer_norm'), c + '0'), 2, axis=1)
        y = a * expit(b)
        y = np.einsum('tdk,dk->td', slide(np.pad(y, ((7, 7), (0, 0))), 15, axis=0), w[c + '2.weight'][:, 0]) + w[c + '2.bias']
        x = x + lin(silu(bn(y, c + '3')), c + '5')
        x = ln(x + 0.5 * ffn(x, k + 'ffn2.sequential.'), k + 'final_layer_norm')
    return lin(x, 'readout')
file = args.session
with open(file, 'rb') as f:
    m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    p = m.find(b'[{"ascii"')
    keys, _ = json.JSONDecoder().raw_decode(m[p:].decode('utf8', 'replace'))
    layout = m.find(bytes.fromhex('03014008000000000000'))
    assert layout > 0
    size = int.from_bytes(m[layout + 10:layout + 18], 'little')
    assert size % 136 == 0
arr = np.memmap(file, mode='r', offset=2112, dtype=[('right', '<f4', 16), ('time', '<f8'), ('left', '<f4', 16)], shape=(size // 136,))
assert np.all(np.diff(arr['time']) >= 0) and abs(arr['time'][0] - keys[0]['start']) < 20
vocab = list(string.ascii_letters + string.digits + string.punctuation) + ['Key.backspace', 'Key.enter', 'Key.space', 'Key.shift']
aliases = {' ': 'Key.space', '\r': 'Key.enter'}
keys = [(a['start'], vocab.index(aliases.get(a['key'], a['key']))) for a in keys if aliases.get(a['key'], a['key']) in vocab]

def target(lo, hi):
    return [v for t, v in keys if arr['time'][lo] <= t <= arr['time'][hi - 1]]

def features(a):
    n = (len(a) - 64) // 16 + 1
    out = []
    win = np.hanning(65)[:-1].astype('f')
    win /= np.linalg.norm(win)
    for t in range(0, n, 512):
        bands = []
        for b, name in enumerate(['left', 'right']):
            raw = slide(a[name][16 * t:16 * min(n, t + 512) + 48], 64, axis=0)[::16]
            y = np.log10(abs(rfft(raw * win, axis=-1)) ** 2 + 1e-06)
            key = ('model.' if is_lstm else 'front.') + '0.batch_norm.'
            sl = slice(16 * b, 16 * (b + 1))
            y = (y - w[key + 'running_mean'][sl, None]) / np.sqrt(w[key + 'running_var'][sl, None] + 1e-05) * w[key + 'weight'][sl, None] + w[key + 'bias'][sl, None]
            key = ('model.' if is_lstm else 'front.') + '1.mlps.' + str(b) + '.mlp.0'
            bands.append(sum((np.maximum(lin(np.roll(y, i, axis=1).reshape(len(y), 528), key), 0) for i in [-1, 0, 1])) / 3)
        joined = np.concatenate(bands, 1)
        out.append(ln(joined, 'model.3.input_norm') if is_lstm else lin(ln(joined, 'front.3'), 'front.4'))
    return np.concatenate(out)

def conformer_logits(a):
    x = features(a)
    out = []
    for s in range(0, len(x), 128):
        l = max(0, s - 32)
        r = min(len(x), s + 128)
        out.extend(encoder(x[l:r + 32])[s - l:r - l])
    return np.asarray(out)

def dist(s, t, delta=0):
    t = np.array(t)
    j = np.arange(len(t) + 1)
    unit = 20000 if delta else 1
    row = j.copy() * unit
    for x in s:
        y = row + unit + delta
        y[1:] = np.minimum(y[1:], row[:-1] + unit * (x != t))
        row = j * unit + np.minimum.accumulate(y - j * unit)
    return int(row[-1])

def direction(x, layer, reverse):
    k = 'model.3.lstm.'
    tag = '_l' + str(layer) + ('_reverse' if reverse else '')
    wi = w[k + 'weight_ih' + tag]
    wh = w[k + 'weight_hh' + tag]
    b = w[k + 'bias_ih' + tag] + w[k + 'bias_hh' + tag]
    out = np.empty((len(x), 304), np.float32)
    h = np.zeros(304, np.float32)
    c = h.copy()
    for s in range(0, len(x), 512):
        ids = np.arange(s, min(s + 512, len(x)))
        if reverse:
            ids = len(x) - 1 - ids
        pre = x[ids] @ wi.T + b
        for j, row in zip(ids, pre):
            i, f, g, o = np.split(row + wh @ h, 4)
            c = expit(f) * c + expit(i) * np.tanh(g)
            h = expit(o) * np.tanh(c)
            out[j] = h
    return out

def bilstm_logits(a):
    x = features(a)
    for layer in range(2):
        x = np.concatenate([direction(x, layer, False), direction(x, layer, True)], axis=1)
    return lin(x, 'model.4')
end = len(arr) // 8000 * 8000
mode = args.mode
spans = [(s, s + 8000) for s in range(0, end, 8000)] if mode in ('windows', 'unpadded', 'beam-input') else [(0, end if mode == 'matched' else len(arr))]
from contextlib import nullcontext
errors = predictions = references = min_extra = max_extra = 0
with args.beam_output.open('xb') if mode == 'beam-input' else nullcontext() as stream:
    for left, right in spans:
        data = arr[max(0, left - 1800):right + 200] if mode in ('windows', 'beam-input') else arr[left:right]
        scores = bilstm_logits(data) if is_lstm else conformer_logits(data)
        ref = target(left, right)
        references += len(ref)
        if stream is not None:
            ids = np.argsort(-scores, axis=1)[:, :10]
            prob = np.exp(np.take_along_axis(scores, ids, axis=1) - scores.max(1, keepdims=True))
            stream.write(struct.pack('<II', len(ids), len(ref)))
            stream.write(bytes(ref))
            stream.write(ids.astype('u1').tobytes())
            stream.write(prob.astype('<f4').tobytes())
            continue
        top = scores.argmax(-1)
        pred = [v for i, v in enumerate(top) if v != 98 and (i == 0 or v != top[i - 1])]
        edits = dist(pred, ref)
        errors += edits
        predictions += len(pred)
        min_extra += dist(pred, ref, 1) - 20000 * edits
        max_extra += 20000 * edits - dist(pred, ref, -1)
if mode == 'beam-input':
    print(f'{len(spans)} windows, {references} reference characters')
else:
    print(dict(model=args.model, protocol=mode, edit_count=errors, reference_count=references, prediction_count=predictions, min_extra=min_extra, max_extra=max_extra, CER_pct=100 * errors / references))
