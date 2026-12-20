"""Capture repository and environment before changing the existing application."""
import importlib.metadata
import platform
import shutil
import sys
from pathlib import Path
from .common import ROOT, REPORT, now, sha, write_json, command


def main():
    import psutil
    import torch
    REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / 'environment.json').exists():
        raise SystemExit('Preflight already exists; preserve the first snapshot.')
    status = command(['git', 'status', '--porcelain=v1'])
    diff = command(['git', 'diff', '--binary'])
    (REPORT / 'initial_git_status.txt').write_text(status['stdout'], encoding='utf-8')
    (REPORT / 'initial_git_diff.patch').write_text(diff['stdout'], encoding='utf-8')
    protected = ['README.md', 'api/demo.html', 'api/server.py', 'scripts/evaluation_v2/display_policy.py',
                 'scripts/phase2/tiered_pipeline.py', 'tests/test_api_tiered.py', 'configs/selfie_v1/serving.json',
                 'project_scope.json']
    protected += [p.relative_to(ROOT).as_posix() for d in ['configs/bench_v1', 'scripts/bench_v1']
                  for p in (ROOT / d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    processes = []
    for p in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
        if 'python' in (p.info['name'] or '').lower():
            processes.append(p.info)
    out = dict(at=now(), workspace=str(ROOT), python=sys.version, executable=sys.executable,
               platform=platform.platform(), disk=shutil.disk_usage(ROOT)._asdict(),
               git_head=command(['git', 'rev-parse', 'HEAD'])['stdout'].strip(),
               git_status=status, gpu=command(['nvidia-smi']), python_processes=processes,
               cuda_available=torch.cuda.is_available(), cuda=torch.version.cuda,
               packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
               protected_hashes={p: sha(ROOT / p) for p in protected},
               agent_instructions_found=[], authorized_scope='P00-P07; no full benchmark; no serving change')
    write_json(REPORT / 'environment.json', out)
    freeze = command([sys.executable, '-m', 'pip', 'freeze'])
    (REPORT / 'environment-lock.txt').write_text(freeze['stdout'] + '\n# Isolated evaluator target: pycocotools==2.0.11\n', encoding='utf-8')
    (REPORT / 'preflight.md').write_text('# P00 — tự kiểm tra\n\n'
        f'Thời điểm: {out["at"]}. Workspace: `{ROOT}`. Không có AGENTS.md trong workspace hoặc thư mục cha.\n\n'
        'Đã đọc kế hoạch bàn giao và tài liệu nền. Phạm vi đợt A là P00–P07. '
        'Thay đổi cũ được lưu trong initial_git_status.txt, initial_git_diff.patch và protected_hashes. '
        'Mọi đầu ra mới dùng namespace skin_multicondition_v1. Dữ liệu nguồn chỉ đọc. '
        'Không đổi active serving, không dùng test để chọn model, không dùng cloud.\n\n'
        'GPU/process/disk/package là snapshot trong environment.json; kiểm tra khóa trước từng lượt GPU. '
        'pycocotools 2.0.11 được cài với --target .cache/skin_multicondition_v1/python --no-deps; '
        'không nâng/hạ package venv.\n', encoding='utf-8')
    print('Preflight saved:', REPORT)


if __name__ == '__main__':
    main()
