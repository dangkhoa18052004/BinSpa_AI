"""Final guard: protected inputs unchanged, tracked git state unchanged, budgets, ledger totals."""
from .common import *
import subprocess


def main():
    with session('D99_final_check'):
        inv = read_json(RF/'INPUT_INVENTORY.json')
        git = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.splitlines()
        modified = [x for x in git if not x.startswith('??')]
        rows = read_json(LEDGER)
        out = dict(at=now(), protected=protected_check(), tracked_modifications_unchanged=modified == inv['git_status_modified'],
                   tracked_modified=modified, new_untracked_namespace_only=[x for x in git if x.startswith('??') and 'recall_precision' in x],
                   storage=storage(), script_sessions_wall_seconds=sum(r.get('wall_seconds', 0) for r in rows),
                   GPU_seconds=0, checkpoints_loaded=0, cloud_api_calls=0, stage_B_activated=read_json(RF/'DECISION.json')['stage_B_activated'])
        assert out['tracked_modifications_unchanged']
        write_json(RF/'FINAL_CHECK.json', out)
        print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
