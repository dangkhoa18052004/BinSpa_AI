"""CPU only: ACNE04 pool + schedule, stage 2 = exact C3 pool/order/config, protocol lock. Refuses to run twice."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import shutil
from collections import Counter, defaultdict
import numpy as np
from .common import *
from scripts.skin_multicondition_v1.recall_recovery import tile_windows
from scripts.skin_multicondition_v1.finetune_data import clipped_targets


def pool_acne04():
    pool, rejected = [], 0
    for r in sorted(read_jsonl(ACNE04_LIST), key=lambda r: r['parent_image_id']):
        pid = r['parent_image_id']; w, h = r['window'][2:]
        gts = [dict(box=a['tile_box'], cls=0, ann_id=a['annotation_id']) for a in r['annotations']]
        com = dict(parent_image_id=pid, source=r['source'], source_sha256=r['source_sha256'], width=w, height=h)
        rows, bad = clipped_targets(gts, (0, 0, w, h)); assert not bad and len(rows) == len(gts)
        pool.append(dict(id=f'a04_full_{pid}', kind='full', window=[0, 0, w, h], annotations=rows, **com))
        for t, win in enumerate(tile_windows(w, h, 1920)):
            rows, cut = clipped_targets(gts, win)
            if cut or not rows:            # same whole-tile rejection as C3; empty tiles are unverified negatives -> skip
                rejected += 1; continue
            pool.append(dict(id=f'a04_tile_{pid}_{t}', kind='tile', window=list(win), annotations=rows, **com))
    return pool, rejected


def schedule(pool, epochs, slots):
    rng = np.random.default_rng(SEED); full = {}; tiles = defaultdict(list); kind = {r['id']: r['kind'] for r in pool}
    for r in pool:
        if r['kind'] == 'full': full[r['parent_image_id']] = r['id']
        else: tiles[r['parent_image_id']].append(r['id'])
    parents = sorted(full); used = Counter(); order = []
    for e in range(1, epochs+1):
        picks = {}
        for p in parents:
            ts = sorted(tiles[p], key=lambda t: (used[t], rng.random())); c = [full[p]]
            for s in range(slots-1):
                v = ts[s % len(ts)] if ts else full[p]; c.append(v); used[v] += 1
            picks[p] = c
        perms = [rng.permutation(parents) for _ in range(slots)]; pos = 0
        for j in range(len(parents)):
            for s in range(slots):
                p = int(perms[s][j]); v = picks[p][s]
                order.append(dict(epoch=e, position=pos, index=len(order), parent_id=p, slot=s, view_id=v, view_kind=kind[v],
                                  augmentation_seed=int(np.random.SeedSequence([SEED, 404, e, pos]).generate_state(1)[0]))); pos += 1
    return order


def main():
    assert not (RF/'PROTOCOL.sha256.json').exists(), 'already locked'
    with session('prepare', 'CPU'):
        pool, rejected = pool_acne04(); order = schedule(pool, STAGE1['epochs'], STAGE1['slots'])
        assert order == schedule(pool, STAGE1['epochs'], STAGE1['slots']) and len(order) % 8 == 0
        cfg = read_json(NB2_CF/'effective_config.json')
        s1 = json.loads(json.dumps(cfg)); s1.update(stage='stage1 ACNE04 one-class localization (label 0 only)', epochs=STAGE1['epochs'],
            inputs=len(order), inputs_per_epoch=len(order)//STAGE1['epochs'], optimizer_calls=len(order)//8)
        write_json(CF/'stage1/effective_config.json', s1); jsonl(CF/'stage1/pool_manifest.jsonl', pool); jsonl(CF/'stage1/sample_order.jsonl', order)
        for a in 'AB':
            (CF/f'arm_{a}').mkdir(parents=True, exist_ok=True)
            for f in ['effective_config.json', 'pool_manifest.jsonl', 'sample_order.jsonl']: shutil.copyfile(NB2_CF/f, CF/f'arm_{a}'/f)
        # ACNE04 training images must not be ACNE-DET val/test or ACNE04 val/test images
        man = read_jsonl(DATA/'manifest.jsonl'); p1 = read_json(ROOT/'datasets/phase1_acne_detection/manifest.json')['images']
        held = {r['sha256'] for r in man if r['split'] != 'train'} | {r['sha256'] for r in p1 if r['split'] != 'train'}
        assert not held & {r['source_sha256'] for r in pool}, 'held-out image in ACNE04 train'
        cover = {a['annotation_id'] for r in pool if r['kind'] == 'tile' for a in r['annotations']}
        tot = sum(len(r['annotations']) for r in pool if r['kind'] == 'full')
        side = [((a['tile_box'][2]-a['tile_box'][0])*(a['tile_box'][3]-a['tile_box'][1]))**.5*1280/max(r['window'][2]-r['window'][0], r['window'][3]-r['window'][1]) for r in pool if r['kind'] == 'tile' for a in r['annotations']]
        stats = dict(images=sum(r['kind'] == 'full' for r in pool), lesions=tot, tiles=sum(r['kind'] == 'tile' for r in pool), rejected_tiles=rejected,
                     lesions_seen_in_a_tile=len(cover), tile_lesion_median_px=float(np.median(side)), inputs=len(order), calls=len(order)//8,
                     fallback_full_inputs=sum(o['slot'] > 0 and o['view_kind'] == 'full' for o in order))
        write_json(RF/'ACNE04_POOL.json', stats)
        write_json(CF/'PROTOCOL.json', dict(version=VERSION, at=now(), status='LOCKED_BEFORE_TRAINING',
            question='Does inserting an ACNE04 one-class localization stage before the unchanged ACNE-DET stage improve C3?',
            arms=dict(A='C3 RF-DETR seed2026 EMA60 (COCO->ACNE-DET), reused', B='COCO->ACNE04 stage1 EMA->ACNE-DET'),
            single_factor='initial weights of the ACNE-DET stage (all tensors except class heads, which get the same fresh seed2026 init as A)',
            stage1=dict(**STAGE1, recipe='same as C3', label='all ACNE04 lesions = class 0', checkpoint='final EMA, no selection'),
            stage2='byte-identical C3 config, pool, order; 60 epochs; final EMA60',
            system='C3 routing: B0 nodule model, NMS .7, S1, T1 thresholds refitted by the same fit35/held5 x8 procedure',
            gates='unchanged G1-G9,S,F and decision order of c3_rf_lr_ab_v1 evaluate.py', use_for_B='detector for the classifier step = arm B only if it beats A under these gates, or on a clear recall gain reviewed with the user; else A',
            test45_used=False, limits=LIMITS))
        files = ['common.py', 'prepare.py', 'engine.py', 'train.py', 'infer.py', 'evaluate.py', 'stage1_check.py']
        lock = dict(at=now(), sha256=sha(CF/'PROTOCOL.json'), locked_files={p.relative_to(ROOT).as_posix(): sha(p) for p in
            [CODE/f for f in files]+[CF/d/f for d in ('stage1', 'arm_A', 'arm_B') for f in ('effective_config.json', 'pool_manifest.jsonl', 'sample_order.jsonl')]})
        write_once(RF/'PROTOCOL.sha256.json', lock); write_once(RF/'protocol_lock.json', lock)
        write_once(RF/'CODE_PREREGISTERED.json', dict(at=now(), evaluate_sha256=sha(CODE/'evaluate.py')))
        old = read_json(ROOT/'reports/c3_rf_lr_ab_v1/protected_files.json')['hashes']
        skip = {'README.md', 'api/server.py', 'api/demo.html'}
        hashes = {p: sha(ROOT/p) for p in old if p not in skip}
        changed = [p for p in hashes if hashes[p] != old[p]]; assert not changed, f'C3 inputs changed since last round: {changed[:5]}'
        write_once(RF/'protected_files.json', dict(at=now(), hashes=hashes))
        print(stats, flush=True)


if __name__ == '__main__':
    main()
