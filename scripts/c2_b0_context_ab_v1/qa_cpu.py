"""CPU technical checks before any GPU work (AMENDMENT A2.1 + sampler/label isolation):
 C1 branch classification on every view of both arms (manifest kind vs old stem rule);
 C2 old views: original TileAwareDataset vs ManifestTileAwareDataset give identical tensors for the same input and RNG state;
 C3 all 464 shift views: ManifestTileAwareDataset output == tile transform branch output (same RNG); the old stem rule would send
    them to the full branch (documented defect);
 C4 sampler: arm A draws with this round's manifest == draws of the ORIGINAL get_dataloader path (RR manifest) for seeds 42/43/44,
    30 epochs; arm B sampler reads the arm-B manifest (contains shift views) and its realised order covers shift views;
 C5 label files of both arms resolve inside runs/c2_b0_context_ab_v1/data and match the manifest boxes.
  python -m scripts.c2_b0_context_ab_v1.qa_cpu"""
import random
from collections import Counter
import numpy as np
import torch
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from scripts.skin_multicondition_v1.train_recovery import ParentSampler, TileAwareDataset
from .trainer import ManifestTileAwareDataset, RecordingParentSampler, arm_paths, label_map, install_label_map, settings_for
from .common import *


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def same(a, b):
    keys = ['img', 'cls', 'bboxes']
    return all(torch.equal(a[k], b[k]) if isinstance(a[k], torch.Tensor) else np.array_equal(a[k], b[k]) for k in keys) and a['im_file'] == b['im_file']


def build(arm):
    install_label_map(label_map(arm))
    st = settings_for(f'{arm}42', 'qa', UF/'qa')
    cfg = get_cfg(overrides={k: v for k, v in st.items() if k not in ('project', 'name', 'exist_ok')})
    data = check_det_dataset(str(arm_paths(arm)['data']))
    ds = build_yolo_dataset(cfg, data['train'], 2, data, mode='train', rect=False, stride=32)
    return cfg, ds


def main():
    out = dict(at=now())
    with session('cpu', 'qa_cpu'):
        rr_rows = read_jsonl(RR_POOL)
        for arm in ARMS:
            rows = read_jsonl(arm_paths(arm)['manifest'])
            kind = {r['id']: r['kind'] for r in rows}
            cfg, ds = build(arm)
            new = ManifestTileAwareDataset(ds, cfg, kind)
            stem = [Path(f).stem for f in ds.im_files]
            old_rule = ['tile' if s.startswith('tile_') else 'full' for s in stem]
            old_idx = [i for i, s in enumerate(stem) if not s.startswith('shift_')]
            shift_idx = [i for i, s in enumerate(stem) if s.startswith('shift_')]
            c1 = dict(views=len(stem), old_views=len(old_idx), shift_views=len(shift_idx),
                      old_views_branch_equal_stem_rule=sum(new.kind_of[i] == old_rule[i] for i in old_idx),
                      shift_views_manifest_tile=sum(new.kind_of[i] == 'tile' for i in shift_idx),
                      shift_views_stem_rule_would_be_full=sum(old_rule[i] == 'full' for i in shift_idx),
                      kinds=dict(Counter(new.kind_of)))
            assert c1['old_views_branch_equal_stem_rule'] == len(old_idx) and c1['shift_views_manifest_tile'] == len(shift_idx)
            # C5 labels
            lf = list(ds.label_files)
            inside = sum(str(UF/'data'/arm) in str(Path(p).absolute()) for p in lf)
            byid = {r['id']: r for r in rows}
            nlab = sum(len(ds.labels[i]['cls']) == len(byid[stem[i]]['annotations']) and
                       sorted(ds.labels[i]['cls'].flatten().astype(int).tolist()) == sorted(a['class_id'] for a in byid[stem[i]]['annotations']) for i in range(len(stem)))
            c5 = dict(label_files=len(lf), inside_round_dir=inside, labels_match_manifest=nlab,
                      cache=str(Path(lf[0]).parent.with_suffix('.cache')), cache_inside_round_dir=str(UF) in str(Path(lf[0]).parent))
            assert inside == len(lf) == nlab
            res = dict(C1=c1, C5=c5)
            if arm == 'A':
                orig = TileAwareDataset(ds, cfg)
                full_i = [i for i in old_idx if old_rule[i] == 'full']
                tile_i = [i for i in old_idx if old_rule[i] == 'tile']
                rng = np.random.default_rng(2026)
                sample = full_i+sorted(rng.choice(tile_i, 190, replace=False).tolist())
                eq = 0
                for n, i in enumerate(sample):
                    seed_all(1000+n)
                    a = orig[i]
                    seed_all(1000+n)
                    b = new[i]
                    eq += same(a, b)
                res['C2'] = dict(checked=len(sample), full=len(full_i), tile=190, identical_tensors=eq,
                                 note='same index, same python/numpy/torch seed: original stem-rule dataset vs manifest dataset')
                assert eq == len(sample)
                # C4 sampler parity vs ORIGINAL path (RR manifest read by train_recovery.get_dataloader)
                c4 = {}
                for s in SEEDS:
                    g1, g2 = torch.Generator().manual_seed(s), torch.Generator().manual_seed(s)
                    p_orig = ParentSampler(ds.im_files, rr_rows, g1)
                    p_new = RecordingParentSampler(ds.im_files, rows, g2)
                    c4[s] = all(list(iter(p_orig)) == list(iter(p_new)) for _ in range(EPOCHS))
                res['C4'] = dict(identical_30_epoch_order_vs_original_sampler=c4)
                assert all(c4.values())
            else:
                # C3: every shift view takes the tile branch (equal to direct tile transform with same RNG)
                eq, diff_full = 0, 0
                for n, i in enumerate(shift_idx):
                    seed_all(5000+n)
                    a = new[i]
                    seed_all(5000+n)
                    b = new.tile_transforms(ds.get_image_and_label(i))
                    eq += same(a, b)
                    if n < 40:
                        seed_all(5000+n)
                        c = ds[i]
                        diff_full += not same(a, c)
                res['C3'] = dict(shift_views=len(shift_idx), equal_tile_branch=eq, first40_differ_from_full_branch=diff_full)
                assert eq == len(shift_idx)
                # tile hyp check from the transform pipeline itself
                persp = [t for t in getattr(new.tile_transforms, 'transforms', []) if t.__class__.__name__ == 'RandomPerspective']
                fpersp = [t for t in getattr(ds.transforms, 'transforms', []) if t.__class__.__name__ == 'RandomPerspective']
                res['C3']['tile_branch_RandomPerspective'] = [dict(translate=t.translate, scale=t.scale, degrees=t.degrees) for t in persp]
                res['C3']['full_branch_RandomPerspective'] = [dict(translate=t.translate, scale=t.scale, degrees=t.degrees) for t in fpersp]
                # C4 for B: sampler reads arm-B manifest; realised shift draws over 30 epochs per seed
                c4 = {}
                for s in SEEDS:
                    p = RecordingParentSampler(ds.im_files, rows, torch.Generator().manual_seed(s))
                    draws = Counter()
                    for _ in range(EPOCHS):
                        for i in iter(p):
                            draws['shift' if stem[i].startswith('shift_') else ('tile' if stem[i].startswith('tile_') else 'full')] += 1
                    c4[s] = dict(draws)
                try:
                    ParentSampler(ds.im_files, rr_rows, torch.Generator().manual_seed(1))
                    fixed_manifest_ok = True
                except KeyError as e:
                    fixed_manifest_ok = f'KeyError {e}: original get_dataloader (fixed RR manifest) cannot index arm-B files'
                res['C4'] = dict(sampler_draws_30_epochs_standalone=c4, tile_parents=len(p.tiles), original_fixed_manifest_path=fixed_manifest_ok,
                                 note='standalone sampler; the realised in-training order is logged per run')
            out[f'arm_{arm}'] = res
            print(arm, json.dumps(res, default=str)[:600], flush=True)
        out['status'] = 'PASS'
        write_json(RF/'qa_cpu.json', out)


if __name__ == '__main__':
    main()
