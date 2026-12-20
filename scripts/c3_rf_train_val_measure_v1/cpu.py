"""Import FIRST in CPU-only scripts. '' does not hide the GPU on this machine; -1 does. CUDA state is fixed at import."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ.setdefault('OMP_NUM_THREADS', '8')
import torch
torch.set_num_threads(8)
assert not torch.cuda.is_available(), 'GPU must be hidden in CPU phase'
