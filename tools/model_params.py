"""Parameter counts for the learned filters used in the DanceTrack efficiency table.

Reports the trainable parameter count (what a paper's "Params" column means), the
full state_dict element count (trainable + registered buffers, i.e. what actually
sits in the .ckpt), and a top-level module breakdown so the numbers can be
related back to the architecture differences that drive FPS.

Run from the TBDTracker repo root:
    python tools/model_params.py
    python tools/model_params.py --device cuda
"""
import argparse
import os.path as osp

import torch

RUNS = '/data/Project/FIlters/filternet-dev/runs'

# (label, ckpt) — the six weights exercised by the efficiency work.
CKPTS = [
    ('KNet (Arch2)', f'{RUNS}/Dance_msl50_0.01_NBWH_CXCYWH/'
     'KNetArch2_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98496.ckpt'),
    ('SKNet', f'{RUNS}/Dance_msl50_0.01_NBWH_CXCYWH/'
     'SK_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98280.ckpt'),
    ('SIKNet', f'{RUNS}/Dance_msl50_0.01_NBWH_CXCYWH/'
     'SIK_sNone_dNone_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.97952.ckpt'),
    ('PKNet', f'{RUNS}/Dance_msl50_0.02_CXCYWH_test/'
     'PKNet_mem5_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/'
     'checkpoints/epoch=4-valAR=0.93004.ckpt'),
    ('PKNet hd32', f'{RUNS}/Dance_msl50_0.02_CXCYWH_test/'
     'PKNet_mem5_hd32_dm16_psi2_pst1_VTAM_actsigmoid_gamma1.0_alpha0.2_sNone_dNone_wd0.001_v0/'
     'checkpoints/epoch=9-valAR=0.92936.ckpt'),
    ('ModePKNet mem8', f'{RUNS}/Dance_msl50_0.01_NBWH_CXCYWH/'
     'VSMMoDEPKNet_hd32_mem8_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.98727.ckpt'),
    ('ModePKNet ghd32', f'{RUNS}/Dance_msl50_0.001_CXCYWH_test/'
     'VSMMoDEPKNet_hd32_mem8_ghd32_s4_d2_wd0.001_lr0.001_v0/checkpoints/epoch=4-valAR=0.99880.ckpt'),
]


def group_of(fqn):
    """Top-level module name, so the table can show where the parameters live."""
    parts = fqn.split('.')
    if parts[0] in ('params', 'loss_fn'):
        return None
    return parts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--top', type=int, default=4, help='how many module groups to print per model')
    args = ap.parse_args()

    from filternet.utils import attempt_load_model

    print(f"{'model':<18}{'class':<28}{'Params':>10}{'state_dict':>12}{'ckpt MB':>9}")
    print('-' * 77)
    for label, ckpt in CKPTS:
        if not osp.isfile(ckpt):
            print(f'{label:<18}{"MISSING":<28}{ckpt}')
            continue
        model = attempt_load_model(ckpt).to(args.device).eval()
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_sd = sum(t.numel() for t in model.state_dict().values())
        size_mb = osp.getsize(ckpt) / 1e6
        print(f'{label:<18}{type(model).__name__:<28}{trainable:>10,}{total_sd:>12,}{size_mb:>9.2f}')

        buckets = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            key = group_of(name)
            if key:
                buckets[key] = buckets.get(key, 0) + p.numel()
        ranked = sorted(buckets.items(), key=lambda kv: -kv[1])[:args.top]
        detail = ', '.join(f'{k} {v:,}' for k, v in ranked)
        noname = trainable - sum(buckets.get(k, 0) for k, _ in ranked)
        print(f'{"":<18}-> {detail}{"; others " + format(noname, ",") if noname > 0 else ""}')

    print('-' * 77)
    print('KF baseline: 0 trainable parameters (analytic constant-velocity filter)')


if __name__ == '__main__':
    main()
