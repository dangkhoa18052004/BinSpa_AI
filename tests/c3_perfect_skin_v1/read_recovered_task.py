"""GET one recovered existing task, export only redacted error diagnostics."""
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_perfect_skin_v1.config import Config, load_local_env
from api.candidates.c3_perfect_skin_v1.provider import PerfectClient, TASK_API


def main():
    recovered = json.loads((ROOT/'runs/c3_perfect_skin_v1/provider_task_recovery_attempt02.json').read_text())
    assert recovered['gateway_job_id'] == 'ac635de6944e41d190b75a54866314f4'
    task = recovered['provider_task_id']
    load_local_env(ROOT/'.env.c3_perfect_skin_v1')
    cfg = Config.from_env()
    client = PerfectClient(cfg)
    raw = client.request('GET', TASK_API+'/task/skin-analysis/'+quote(task, safe=''), client.clock()+30, api=True)
    obj = json.loads(raw)
    def clean(value):
        if type(value) in (int,float,bool) or value is None:
            return value
        if not isinstance(value,str):
            return None
        value = value.replace(cfg.key, '[credential-redacted]') if cfg.key else value
        value = re.sub(r'https?://\S+', '[url-redacted]', value)
        value = re.sub(r'(?i)bearer\s+\S+', 'Bearer [redacted]', value)
        value = re.sub(r'[A-Za-z0-9_+/=-]{55,}', '[opaque-id-redacted]', value)
        return value[:512]
    errors = {}
    allowed = {'error','error_code','error_message','code','message','detail','reason','error_type','errors'}
    def walk(value, prefix='', depth=0):
        if depth > 4 or not isinstance(value,dict):return
        for key,item in value.items():
            if not isinstance(key,str) or not re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,48}', key):continue
            name = prefix+'.'+key if prefix else key
            if key in allowed:
                if isinstance(item,dict):walk(item,name,depth+1)
                elif not isinstance(item,list):errors[name]=clean(item)
            elif key in ('data','results','result'):
                walk(item,name,depth+1)
    walk(obj)
    data=obj.get('data',{})
    receipt=dict(at=datetime.now(timezone(timedelta(hours=7))).isoformat(),
                 scope='One GET for the exact existing task recovered from the known gateway RAM job',
                 gateway_job_id=recovered['gateway_job_id'],
                 provider_task_id_sha256=hashlib.sha256(task.encode()).hexdigest(),
                 root_fields=[k for k in obj if re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,48}',k)],
                 data_fields=[k for k in data if re.fullmatch('[A-Za-z_][A-Za-z0-9_]{0,48}',k)],
                 response_status=obj.get('status'),task_status=data.get('task_status'),
                 error_fields=errors,post_calls=0,new_tasks_created=0,raw_response_saved=False)
    (ROOT/'reports/c3_perfect_skin_v1/provider_error_attempt02.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':main()
