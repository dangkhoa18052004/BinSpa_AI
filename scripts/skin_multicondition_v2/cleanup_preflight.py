"""Read-only validation of the exact user-authorized 17 image caches."""
import csv
import os
import stat
import gc
import psutil
import cv2
import numpy as np
from .common import *


def main():
    manifest=ROOT/'reports/storage_cleanup_candidates_20261112.csv'
    with manifest.open(encoding='utf-8-sig') as stream: entries=list(csv.DictReader(stream))
    assert len(entries)==17 and len({r['relative_path'] for r in entries})==17
    processes=[]; blocked=[]
    for p in psutil.process_iter(['pid','name','cmdline']):
        if (p.info['name'] or '').lower() not in ['python.exe','pythonw.exe']:continue
        args=p.info['cmdline'] or [];cmd=' '.join(args);processes.append(p.info)
        if p.pid!=os.getpid() and any(x in cmd.replace('\\','/') for x in ['scripts/phase2/','scripts.phase2.','scripts/train_v2/','scripts.train_v2.','scripts/bench_v1/','scripts.bench_v1.','api/server.py']):blocked.append(p.info)
    assert not blocked,f'Potential old cache consumers: {blocked}'
    out=[]; source_seen=set()
    for row in entries:
        path=ROOT/row['relative_path'];resolved=path.resolve(strict=True)
        assert resolved.is_relative_to((ROOT/'datasets').resolve()) and path.is_file() and path.suffix=='.npy'
        for ancestor in [path,*path.parents]:
            assert not (ancestor.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT),f'Reparse point: {ancestor}'
            if ancestor==ROOT:break
        assert path.stat().st_size==int(row['bytes'])
        split=path.stem.removeprefix('cache_').removesuffix('_256')
        index=path.with_name(path.stem+'_paths.txt');paths=index.read_text(encoding='utf-8').split('\n')
        crop_manifest=path.parent/'crop_manifest.csv'
        with crop_manifest.open(encoding='utf-8-sig') as stream: crops=[r for r in csv.DictReader(stream) if r['split']==split]
        assert paths==[r['crop_path'] for r in crops]
        source_root=ROOT/'datasets/phase2_acne_type' if 'phase2_cv' in path.parts else path.parent
        for rel in paths:
            source=source_root/rel
            if source not in source_seen: assert source.is_file(),f'Missing source {source}';source_seen.add(source)
        array=np.load(path,mmap_mode='r');assert array.dtype==np.uint8 and array.shape==(len(paths),256,256,3)
        samples=sorted({0,len(paths)//2,len(paths)-1})
        for i in samples:
            decoded=cv2.imread(str(source_root/paths[i]));assert decoded is not None
            recreated=cv2.resize(decoded,(256,256),interpolation=cv2.INTER_AREA)[:,:,::-1]
            assert np.array_equal(array[i],recreated),(path,i)
        del array;gc.collect()
        out.append(dict(absolute_path=str(resolved),bytes=path.stat().st_size,status='PLANNED_VALIDATED',
                        source_root=str(source_root),manifest=str(crop_manifest),manifest_sha256=sha(crop_manifest),
                        index=str(index),index_sha256=sha(index),rows=len(paths),sample_indices=samples,
                        reason='Derived RGB256 image cache; all source paths exist and first/middle/last reconstruction matches'))
        print('Validated',row['relative_path'],flush=True)
    write_json(ROOT/'reports/storage_cleanup_dry_run_20261113.json',dict(at=now(),authorization='User explicitly authorized exactly 17 listed caches in this session',
        status='READY',allowlist_sha256=sha(manifest),entries=out,bytes=sum(r['bytes'] for r in out),
        unique_sources_checked=len(source_seen),processes=processes,no_gpu_job_started=True,
        limitation='Sample pixel reconstruction, not a full 42.9 GiB bytewise rebuild; paths/schema checked for all rows'))


if __name__=='__main__':main()
