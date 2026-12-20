"""READ ONLY: API-key authentication and Standard SD SKU cost; never uploads.

Do not query legacy /v1.0/client/credit using an API key: the official unit
OpenAPI requires an access_token there. Balance/entitlement remain dashboard
checks unless the account supplies a verified modern read-only contract.
"""
import json
import math
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1.config import Config, load_local_env
from api.candidates.c3_perfect_skin_v1.provider import API, TASK_API, PerfectClient, SafeError


def select_sd_cost(rows):
    selected = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        description = row.get('description')
        amount = row.get('amount')
        if row.get('run_task_url') != TASK_API+'/task/skin-analysis':
            continue
        if not isinstance(description, str) or not re.search(r'\bSD\b.*\b1\s*[~\-\u2013]\s*4\b', description, re.I):
            continue
        if type(amount) not in (float, int) or not math.isfinite(amount) or amount <= 0:
            continue
        if row.get('unit') != 'result_image' or row.get('proc_unit') != 1:
            continue
        selected.append(float(amount))
    unique = sorted(set(selected))
    return unique[0] if len(unique) == 1 else None


def check(config, client=None):
    result = dict(status='MISSING_KEY', auth_verified=False, task_creation_allowed=False,
                  standard_v21_sd_cost=None, available_units=None, entitlement_verified=False,
                  metadata_get_calls=0, upload_requests=0, paid_task_attempts=0, units_used=0)
    if not config.key:
        return result
    if config.auth_mode != 'bearer':
        result['status'] = 'UNSUPPORTED_AUTH_MODE'
        return result
    client = client or PerfectClient(config)
    end = time.monotonic()+60
    token = None
    rows = []
    try:
        for _ in range(15):
            params = {'page_size': 20}
            if token:
                params['starting_token'] = token
            result['metadata_get_calls'] += 1
            raw = client.request('GET', API+'/credit/feature-cost', end, api=True, params=params)
            obj = json.loads(raw)
            page = obj.get('result')
            if not isinstance(page, dict) or not isinstance(page.get('skus'), list) or len(page['skus']) > 20:
                raise SafeError('cost_schema_unknown')
            rows.extend(page['skus'])
            token = page.get('next_token')
            if token is None:
                break
            if not isinstance(token, str) or not token or len(token) > 2048:
                raise SafeError('cost_schema_unknown')
        else:
            raise SafeError('cost_page_limit')
        cost = select_sd_cost(rows)
        result.update(status='READ_ONLY_CHECK_OK' if cost is not None else 'AUTH_OK_COST_UNKNOWN',
                      auth_verified=True, standard_v21_sd_cost=cost)
        # Catalog and authentication do not prove account permission or balance.
        # No flag/config is auto-enabled and no paid operation is performed here.
        return result
    except SafeError as ex:
        result.update(status='READ_ONLY_CHECK_FAILED', error=ex.code)
        return result
    except Exception:
        result.update(status='READ_ONLY_CHECK_FAILED', error='cost_schema_unknown')
        return result


def main():
    local = ROOT/'.env.c3_perfect_skin_v1'
    if local.is_file():
        load_local_env(local)
    result = check(Config.from_env())
    result['at'] = datetime.now(timezone(timedelta(hours=7))).isoformat()
    target = ROOT/'reports/c3_perfect_skin_v1/account_preflight.json'
    target.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
