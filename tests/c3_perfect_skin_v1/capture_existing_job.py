"""GET-only diagnostics capture for an existing gateway job; never submits.

No API credential is read by this helper; the gateway queries its known task.
"""
import argparse
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
BASE = 'http://127.0.0.1:8013'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[a-f0-9]{32}', args.job):
        raise SystemExit('Invalid internal job ID')
    r = requests.get(BASE+'/api/skin/jobs/'+args.job, timeout=10)
    if r.status_code != 200:
        raise SystemExit('Job expired/unknown. No task will be created.')
    j = r.json()
    c3, skin = j.get('c3', {}), j.get('skin_api', {})
    result = c3.get('result', {})
    predictions = result.get('predictions', [])
    diagnostic = requests.get(BASE+'/api/skin/jobs/'+args.job+'/provider-status', timeout=40)
    # Fixed low-sensitivity fields only; no image/URL or provider task ID export.
    d = diagnostic.json()
    receipt = dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(), attempt=2,
                   job_id=args.job, job_status=j.get('status'), seed=j.get('seed'),
                   c3_status=c3.get('status'), c3_elapsed_ms=c3.get('elapsed_ms'),
                   c3_predictions=len(predictions), bundle_sha256=result.get('bundle_sha256'),
                   threshold_profile=result.get('threshold_profile'),
                   routing_valid=all((p['source']=='B0')==(p['class_id']==4) for p in predictions),
                   perfect_status=skin.get('status'), perfect_elapsed_ms=skin.get('elapsed_ms'),
                   normalized_error=skin.get('error'), provider_engine_code=skin.get('provider_code'),
                   task_known=skin.get('task_known'), task_creation_uncertain=skin.get('task_creation_uncertain'),
                   existing_task_get_http=diagnostic.status_code,
                   existing_task_get_status=d.get('task_status'), existing_task_get_engine_code=d.get('provider_code'),
                   existing_task_get_error=d.get('error'),
                   units_actual=0, gross_debit_units=9, refunded_units=9,
                   billing_evidence='billing_reconciliation_attempt02.json',
                   helper_requests='GET only; one local job GET, one GET-only provider-status call',
                   new_paid_tasks_created_by_helper=0)
    folder = ROOT/'reports/c3_perfect_skin_v1'
    (folder/'live_smoke_attempt02.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
