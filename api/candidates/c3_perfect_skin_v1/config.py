"""Independent gateway configuration; never imports model/training code."""
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Config:
    key: str = field(default='', repr=False)
    enabled: bool = False
    account_verified: bool = False
    auth_mode: str = ''
    c3_url: str = 'http://127.0.0.1:8012'
    units_per_task: int = 9
    storage_hosts: tuple = ('yce-us.s3-accelerate.amazonaws.com', 's3-us-west-2.amazonaws.com')
    ledger: Path = ROOT / 'runs/c3_perfect_skin_v1/smoke_budget.json'
    ttl: float = 900
    deadline: float = 120
    max_polls: int = 30
    port: int = 8013

    def __post_init__(self):
        u = urlsplit(self.c3_url)
        if u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost') or u.username or u.password or u.path not in ('', '/') or u.query or u.fragment:
            raise ValueError('C3_BASE_URL must be an HTTP loopback origin')
        if self.units_per_task < 1 or self.units_per_task > 10:
            raise ValueError('Verified units must be between 1 and 10')
        # Exact publicly documented storage host only. No broad AWS/CDN suffix.
        if any(h not in ('yce-us.s3-accelerate.amazonaws.com', 's3-us-west-2.amazonaws.com') for h in self.storage_hosts):
            raise ValueError('Storage host requires a reviewed provider contract')

    @property
    def ready(self):
        return bool(self.enabled and self.account_verified and self.key and self.auth_mode == 'bearer')

    @classmethod
    def from_env(cls):
        yes = lambda k: os.getenv(k, '').lower() == 'true'
        return cls(key=os.getenv('PERFECT_API_KEY', ''), enabled=yes('PERFECT_ENABLED'),
                   account_verified=yes('PERFECT_ACCOUNT_VERIFIED'), auth_mode=os.getenv('PERFECT_AUTH_MODE', ''),
                   c3_url=os.getenv('C3_BASE_URL', 'http://127.0.0.1:8012').rstrip('/'),
                   units_per_task=int(os.getenv('PERFECT_VERIFIED_UNITS_PER_TASK', '9')))


def load_local_env(path):
    """Explicit ignored local file, no expansion, echo or automatic .env discovery."""
    allowed = {'PERFECT_API_KEY', 'PERFECT_ENABLED', 'PERFECT_ACCOUNT_VERIFIED',
               'PERFECT_AUTH_MODE', 'C3_BASE_URL', 'PERFECT_VERIFIED_UNITS_PER_TASK'}
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        k, sep, v = line.partition('=')
        if not sep or k.strip() not in allowed:
            raise ValueError('Unsupported local configuration entry')
        os.environ.setdefault(k.strip(), v.strip().strip('\"\''))
