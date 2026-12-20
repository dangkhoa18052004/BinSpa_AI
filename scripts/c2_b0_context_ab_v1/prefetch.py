"""I/O-only image prefetch for the training dataset (post-lock execution record PL1).

Why: with workers=0 (B0 setting, kept) PNG decoding of 3448x4600 full views runs serially with the GPU step; measured dry-run
epochs took 113-131 s instead of ~83 s, which would exceed the GPU budget for six runs.
What: while the trainer consumes image i at position p of the realised epoch order (RecordingParentSampler.realised[-1]), a
thread pool decodes the next `ahead` positions with the very same function Ultralytics uses (ultralytics.utils.patches.imread,
same flags). Ultralytics' BaseDataset.load_image is unchanged: it calls the module-level `imread` name, which is redirected to
return the prefetched array for exactly that file/position (else it falls back to the original call). Resize, buffer logic,
augmentation and every RNG draw are untouched; decoding draws no random numbers. Verified bitwise on CPU and by batch digests
on GPU before any main run (training_checks.json)."""
from concurrent.futures import ThreadPoolExecutor
import ultralytics.data.base as ul_base

ORIG_IMREAD = ul_base.imread
ACTIVE = {'p': None}


class Prefetcher:
    def __init__(self, files, sampler, flags, ahead=8, workers=4):
        self.files, self.sampler, self.flags, self.ahead = list(files), sampler, flags, ahead
        self.pool = ThreadPoolExecutor(workers)
        self.order, self.seen, self.pos, self.cur = None, 0, 0, None
        self.fut = {}
        self.hits = self.misses = self.unused = self.out_of_order = 0

    def advance(self, index):
        if len(self.sampler.realised) != self.seen:   # a new epoch order was drawn by the sampler
            self.seen = len(self.sampler.realised)
            self.order, self.pos = self.sampler.realised[-1], 0
            for _, f in self.fut.values():
                f.cancel()
            self.fut = {}
        if self.order is None or self.pos >= len(self.order) or self.order[self.pos] != index:
            self.cur = None
            self.out_of_order += 1
            return
        self.cur = self.pos
        for p in range(self.pos, min(self.pos+self.ahead, len(self.order))):
            if p not in self.fut:
                path = self.files[self.order[p]]
                self.fut[p] = (path, self.pool.submit(ORIG_IMREAD, path, self.flags))
        self.pos += 1

    def get(self, f, flags):
        p = self.cur
        if p is not None and p in self.fut and self.fut[p][0] == f and flags == self.flags:
            self.hits += 1
            return self.fut.pop(p)[1].result()
        self.misses += 1
        return ORIG_IMREAD(f, flags)

    def done(self):
        if self.cur is not None and self.fut.pop(self.cur, None) is not None:
            self.unused += 1   # image served from Ultralytics' own recent-image buffer
        self.cur = None

    def stats(self):
        return dict(hits=self.hits, misses=self.misses, unused=self.unused, out_of_order=self.out_of_order)


def patched_imread(filename, flags=None):
    p = ACTIVE['p']
    if flags is None:
        import cv2
        flags = cv2.IMREAD_COLOR
    return p.get(filename, flags) if p is not None else ORIG_IMREAD(filename, flags)


def install(prefetcher):
    ACTIVE['p'] = prefetcher
    ul_base.imread = patched_imread
