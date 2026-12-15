"""Open-loop equivalence check for the batched learned-filter state bank.

Feeds one identical observation sequence to the reference implementation
(``BaseKNet``, one instance per tracklet, exactly how the trackers call it today)
and to ``BatchedKNetBank``, and compares the CV state after every frame.

Association is deliberately NOT involved: the detection schedule is fixed up
front, so any divergence is attributable to state routing rather than to the
chaotic feedback of a tracking pipeline.

Run from the TBDTracker repo root:
    python tools/test_batched_knet_equivalence.py
    python tools/test_batched_knet_equivalence.py --ckpt /path/to.ckpt --device cuda
"""
import argparse
import importlib.util
import os.path as osp
import sys
import time

import numpy as np
import torch

REPO = osp.dirname(osp.dirname(osp.abspath(__file__)))


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def build_model(ckpt, device):
    if ckpt:
        from filternet.utils import attempt_load_model
        model = attempt_load_model(ckpt)
    else:
        from filternet.models import MOTKalmanNetArch2
        from filternet.params import CVMOTXYWHParams
        torch.manual_seed(0)
        model = MOTKalmanNetArch2(params=dict(type=CVMOTXYWHParams,
                                              dt=1,
                                              dim_state=8,
                                              obs_ind=[0, 2, 4, 6]))
    return model.to(device).eval()


def make_schedule(n_tracks, n_frames, rng, born_gap=2):
    """Per-frame list of (track, xywh) for tracks that receive a detection.

    ``born_gap=0`` births every track on frame 0, which is what stresses the
    pool's short-history path: all rows then cross the young/padded boundary on
    the same frames instead of being spread out.
    """
    tracks = []
    for i in range(n_tracks):
        x = rng.uniform(100, 1000)
        y = rng.uniform(100, 700)
        tracks.append(dict(x=x, y=y, vx=rng.uniform(-6, 6), vy=rng.uniform(-6, 6), w=rng.uniform(20, 90),
                           h=rng.uniform(30, 140), born=i * born_gap, die=rng.integers(n_frames // 2, n_frames + 1)))
    schedule = []
    for t in range(n_frames):
        frame = []
        for k, tr in enumerate(tracks):
            if tr['born'] > t or t >= tr['die']:
                continue
            tr['x'] += tr['vx'] + rng.normal(0, 1.5)
            tr['y'] += tr['vy'] + rng.normal(0, 1.5)
            tr['w'] = max(5.0, tr['w'] + rng.normal(0, 1.0))
            tr['h'] = max(5.0, tr['h'] + rng.normal(0, 1.0))
            frame.append((k, np.array([tr['x'], tr['y'], tr['w'], tr['h']], dtype=np.float32)))
        schedule.append(frame)
    return tracks, schedule


def run_reference(model, img_size, tracks, schedule):
    base = _load_module('_ref_base_knet', osp.join(REPO, 'tracker/trackers/motion_models/base_knet.py'))
    handles = {}
    states = {}
    for t, frame in enumerate(schedule):
        detected = set()
        # ByteTrack order: predict the whole pool first, then update the matched subset.
        for k, h in handles.items():
            h.predict(is_activated=(k in [kk for kk, _ in frame] or True))
        for k, obs in frame:
            detected.add(k)
            if k not in handles:
                handles[k] = base.BaseKNet(model, img_size)
                handles[k].initialize(obs)
            else:
                handles[k].update(obs)
        for k, h in handles.items():
            states.setdefault(k, []).append(np.array(h.kf.x, dtype=np.float64))
        for k in list(handles):
            if k not in detected and t >= tracks[k]['die']:
                handles.pop(k)
    return states


def run_banked(bk, model, img_size, tracks, schedule):
    bank = bk.BatchedKNetBank(model)
    handles = {}
    states = {}
    for t, frame in enumerate(schedule):
        detected = set()
        for k, h in handles.items():
            h.predict(is_activated=True)
        for k, obs in frame:
            detected.add(k)
            if k not in handles:
                handles[k] = bk.BatchedKNet(model, img_size, bank=bank)
                handles[k].initialize(obs)
            else:
                handles[k].update(obs)
        bank.flush()
        for k in handles:
            states.setdefault(k, []).append(np.array(handles[k].kf.x, dtype=np.float64))
        for k in list(handles):
            if k not in detected and t >= tracks[k]['die']:
                handles[k].drop()
                del handles[k]
    return states, bank


def bench_throughput(model, img_size, counts, steps, device):
    """Steps/frame vs tracks, so the batching payoff can be read off directly.

    The trackers' own frame loop is bypassed here: this isolates the motion
    model, which is what the efficiency column of a paper actually reports.
    """
    base = _load_module('_ref_base_knet', osp.join(REPO, 'tracker/trackers/motion_models/base_knet.py'))
    bk = _load_module('_batched_knet', osp.join(REPO, 'tracker/trackers/motion_models/batched_knet.py'))
    rng = np.random.default_rng(0)
    obs = rng.uniform(50, 900, size=(512, 4)).astype(np.float32)

    def timeit(fn, warmup=3, repeat=8):
        for _ in range(warmup):
            fn()
        if device != 'cpu':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(repeat):
            fn()
        if device != 'cpu':
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / repeat / steps * 1e3  # ms per frame step

    print(f'device={device}   (ms per motion-model frame step)')
    print('tracks   per-track    batched    speedup')
    for n in counts:
        # Draw the whole observation stream up front so the numpy RNG never
        # lands inside a timed region.
        o = obs[rng.integers(0, 512, size=(steps, n))]
        refs = [base.BaseKNet(model, img_size) for _ in range(n)]
        for j, h in enumerate(refs):
            h.initialize(o[0, j])

        def per_track(_refs=refs, _o=o):
            for i in range(steps):
                for j, h in enumerate(_refs):
                    h.predict(is_activated=True)
                    h.update(_o[i, j])

        bank = bk.BatchedKNetBank(model)
        handles = [bk.BatchedKNet(model, img_size, bank=bank) for _ in range(n)]
        for j, h in enumerate(handles):
            h.initialize(o[0, j])

        def batched(_handles=handles, _bank=bank, _o=o):
            for i in range(steps):
                for h in _handles:
                    h.predict(is_activated=True)
                _bank.flush()
                for j, h in enumerate(_handles):
                    h.update(_o[i, j])
                _bank.flush()

        t_ref, t_bat = timeit(per_track), timeit(batched)
        print(f'{n:7d}  {t_ref:9.3f}  {t_bat:9.3f}  {t_ref / t_bat:8.2f}x')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--tracks', type=int, default=12)
    ap.add_argument('--frames', type=int, default=60)
    ap.add_argument('--born_gap', type=int, default=2,
                    help='0 births every track on frame 0, which stresses the pool short-history path')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--bench', action='store_true', help='time per-track vs batched across track counts')
    ap.add_argument('--bench_counts', default='4,8,16,32,64,128,256',
                    help='comma separated track counts for --bench; keep it small on CPU, the large counts dominate')
    args = ap.parse_args()

    bk = _load_module('_batched_knet', osp.join(REPO, 'tracker/trackers/motion_models/batched_knet.py'))
    model = build_model(args.ckpt, args.device)
    img_size = (1920, 1080)
    if args.bench:
        counts = [int(v) for v in args.bench_counts.split(',')]
        bench_throughput(model, img_size, counts, 30, args.device)
        return 0
    rng = np.random.default_rng(args.seed)
    tracks, schedule = make_schedule(args.tracks, args.frames, rng, args.born_gap)

    ref = run_reference(model, img_size, tracks, schedule)
    got, bank = run_banked(bk, model, img_size, tracks, schedule)

    worst = 0.0
    worst_rel = 0.0
    worst_where = None
    assert set(ref) == set(got), f'track sets differ: {set(ref) ^ set(got)}'
    for k in ref:
        a, b = np.array(ref[k]), np.array(got[k])
        assert a.shape == b.shape, f'track {k}: {a.shape} vs {b.shape}'
        # The state magnitude varies by orders of magnitude across dims (pixels vs
        # velocity vs w/h), so relative error is the only meaningful criterion:
        # an absolute tolerance would be dominated by whichever dim is largest.
        scale = np.maximum(np.abs(a).max(axis=1, keepdims=True), 1e-9)
        rel = (np.abs(a - b) / scale).max()
        if rel > worst_rel:
            worst_rel = rel
            worst = np.abs(a - b).max()
            worst_where = (k, int(np.argmax((np.abs(a - b) / scale).max(axis=1))))
    if args.debug:
        for t in range(args.frames):
            pairs = [(np.array(ref[k][t]), np.array(got[k][t])) for k in ref if t < len(ref[k]) and t < len(got[k])]
            if not pairs:
                continue
            dd = max(np.abs(a - b).max() for a, b in pairs)
            rel = max(np.abs(a - b).max() / max(np.abs(a).max(), 1e-9) for a, b in pairs)
            print(f'frame {t:3d}  tracks={len(pairs):2d}  max_abs={dd:.3e}  max_rel={rel:.3e}')
        return 0
    print(f'tracks={len(ref)} frames={args.frames} device={args.device} ckpt={"yes" if args.ckpt else "random"}')
    where = 'no difference recorded' if worst_where is None else \
        f'at track {worst_where[0]} frame {worst_where[1]}'
    print(f'max relative state diff = {worst_rel:.3e}  (abs {worst:.3e}) {where}')
    print(f'batched calls: predict={bank.stats["predict_batches"]} update={bank.stats["update_batches"]} '
          f'init={bank.stats["inits"]}')
    ok = worst_rel < 1e-5
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
