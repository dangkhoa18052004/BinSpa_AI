"""One step for one seed. Usage: step 2027 train|classify|evaluate"""
import importlib
import sys
from .bind import bind, SEEDS

if __name__ == '__main__':
    seed, name = int(sys.argv[1]), sys.argv[2]; assert seed in SEEDS and name in ('train', 'classify', 'evaluate')
    bind(f'seed_{seed}', seed); m = importlib.import_module(f'scripts.c3_classifier_b_v1.{name}'); assert m.RF.name == m.UF.name == f'seed_{seed}' and m.SEED == seed
    sys.argv = [name]+([] if name == 'train' else ['B9']); m.main()
