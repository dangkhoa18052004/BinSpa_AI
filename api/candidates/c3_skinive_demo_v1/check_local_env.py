"""Secret-safe format check for the local Skinive env file.

Reads the file only; no network, no os.environ changes. Output contains key
names, 'set'/'empty', non-secret settings (enabled, cap, C3 URL) and issue
codes. It never prints, logs or stores a credential value, its length or a
fragment of it.
Usage:
  python api/candidates/c3_skinive_demo_v1/check_local_env.py [--env-file .env.c3_skinive_demo_v1]
Exit code: 0 = no issues, 1 = issues found, 2 = file missing.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_skinive_demo_v1.config import ENV_FILE, ENV_KEYS, HARD_SCAN_CAP, Config

SECRETS = ('SKINIVE_WIDGET_KEY', 'SKINIVE_API_TOKEN', 'SKINIVE_DERM_API_TOKEN')


def credential_issues(name, value):
    """Issue codes for a credential value; never echoes the value."""
    out = []
    low = value.lower()
    if any(c.isspace() for c in value):
        out.append(f'{name}:contains_whitespace')
    if '://' in value or low.startswith(('http', 'www.')):
        out.append(f'{name}:looks_like_full_url_paste_only_the_key')
    if low.startswith('key='):
        out.append(f'{name}:remove_key=_prefix')
    elif any(c in value for c in '?&#'):
        out.append(f'{name}:contains_url_characters_?&#')
    if low.startswith('bearer'):
        out.append(f'{name}:remove_Bearer_prefix')
    if any(c in value for c in '"\'<>'):
        out.append(f'{name}:contains_quotes_or_brackets')
    return out


def check(path):
    path = Path(path)
    if not path.exists():
        return {'file': 'missing', 'issues': ['env_file_missing']}, 2
    values, issues = {}, []
    for n, raw in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith('#'):
            continue
        k, sep, v = line.partition('=')
        k = k.strip()
        if not sep or k not in ENV_KEYS:
            # The gateway refuses to start on such a line. Report the line number only.
            issues.append(f'line_{n}:unsupported_entry_gateway_will_refuse')
            continue
        if k in values:
            issues.append(f'{k}:duplicate_line_{n}')
        values[k] = v.strip().strip('"\'')

    widget, token = values.get('SKINIVE_WIDGET_KEY', ''), values.get('SKINIVE_API_TOKEN', '')
    status = {k: ('set' if values.get(k) else 'empty') for k in SECRETS + ('SKINIVE_PRODUCT_ID',)}
    if not widget and not values.get('SKINIVE_DERM_API_TOKEN'):
        issues.append('no_analysis_credential:fill_SKINIVE_WIDGET_KEY_or_SKINIVE_DERM_API_TOKEN')
    for name in SECRETS:
        if values.get(name):
            issues += credential_issues(name, values[name])
    for i, a in enumerate(SECRETS):
        for b in SECRETS[i + 1:]:
            if values.get(a) and values.get(a) == values.get(b):
                issues.append(f'{a}_equals_{b}:they_are_different_credentials')

    pid = values.get('SKINIVE_PRODUCT_ID', '')
    if pid and not pid.isdigit():
        issues.append('SKINIVE_PRODUCT_ID:not_numeric')
    if pid and not token:
        issues.append('SKINIVE_PRODUCT_ID:set_without_api_token_(only_used_by_read_only_preflight)')

    enabled = values.get('SKINIVE_ENABLED', '').lower()
    if enabled not in ('true', 'false', ''):
        issues.append('SKINIVE_ENABLED:must_be_true_or_false')
    cap = values.get('SKINIVE_SCAN_CAP', '1')
    if not (cap.isdigit() and 1 <= int(cap) <= HARD_SCAN_CAP):
        issues.append(f'SKINIVE_SCAN_CAP:must_be_1_to_{HARD_SCAN_CAP}')
    c3 = values.get('C3_BASE_URL', 'http://127.0.0.1:8012').rstrip('/')
    try:
        Config(c3_url=c3, contract={})
    except ValueError:
        issues.append('C3_BASE_URL:must_be_http_loopback_origin')

    report = {'file': 'present', **status,
              'SKINIVE_ENABLED': enabled or 'unset(false)',
              'SKINIVE_SCAN_CAP': cap if cap.isdigit() else 'invalid',
              'C3_BASE_URL': c3 if 'C3_BASE_URL:must_be_http_loopback_origin' not in issues else 'invalid',
              'issues': issues,
              'note': 'Format check only. It cannot tell whether the key is valid or has quota; that needs a live scan.'}
    return report, (1 if issues else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--env-file', default=str(ENV_FILE))
    report, code = check(p.parse_args().env_file)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    sys.exit(code)


if __name__ == '__main__':
    main()
