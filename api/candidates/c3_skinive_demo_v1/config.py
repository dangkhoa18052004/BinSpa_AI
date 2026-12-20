"""Independent Skinive gateway configuration.

Never reads the Perfect env file, never auto-discovers .env files, never
imports model/training code. The provider stays unusable until the reviewed
contract file is VERIFIED (scanner host confirmed from the account's own
generated widget link) AND the local operator explicitly enables it.

Two different Skinive credentials exist and are never interchanged:
* SKINIVE_WIDGET_KEY   - pharmacy-scoped widget key; the ONLY credential the
                         documented scan route accepts. Spends scan credits.
* SKINIVE_API_TOKEN    - management (client API) Bearer token; read-only use
                         here (products/usage/history). Cannot create scans.
* SKINIVE_DERM_API_TOKEN - Dermatology API (Cloud API product) token, raw value
                         in 'Authorization:' (no Bearer). Sent ONLY by the
                         one-image CLI probe derm_probe.py; the 8014 gateway
                         and UI never read it.
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
NAMESPACE = 'c3_skinive_demo_v1'
CONTRACT_PATH = ROOT / 'configs' / NAMESPACE / 'provider_contract.json'
LEDGER_PATH = ROOT / 'runs' / NAMESPACE / 'scan_ledger.json'
ENV_FILE = ROOT / f'.env.{NAMESPACE}'
HARD_SCAN_CAP = 5            # whole integration round (plan section 7)
INTEGRATION_MODES = ('direct_api', 'widget_sdk', 'insufficient_access', 'contract_pending')
ENV_KEYS = {'SKINIVE_WIDGET_KEY', 'SKINIVE_API_TOKEN', 'SKINIVE_DERM_API_TOKEN', 'SKINIVE_PRODUCT_ID',
            'SKINIVE_ENABLED', 'SKINIVE_SCAN_CAP', 'C3_BASE_URL'}


def load_contract(path=CONTRACT_PATH):
    """Reviewed, secret-free contract. Missing/invalid => contract_pending."""
    try:
        obj = json.loads(Path(path).read_text(encoding='utf-8'))
        if not isinstance(obj, dict) or obj.get('integration_mode') not in INTEGRATION_MODES:
            raise ValueError
        return obj
    except Exception:
        return {'integration_mode': 'contract_pending', 'status': 'CONTRACT_PENDING', 'contract_version': None}


def https_origin(value):
    """Exact https origin (no path/query/userinfo) or None."""
    try:
        u = urlsplit(value)
        if (u.scheme == 'https' and u.hostname and not u.username and not u.password and u.port in (None, 443)
                and u.path in ('', '/') and not u.query and not u.fragment):
            return f'https://{u.hostname}'
    except Exception:
        pass
    return None


@dataclass
class Config:
    widget_key: str = field(default='', repr=False)
    api_token: str = field(default='', repr=False)
    derm_token: str = field(default='', repr=False)
    product_id: str = ''
    enabled: bool = False
    scan_cap: int = 1          # first live scan alone; raise to <=5 only after review
    c3_url: str = 'http://127.0.0.1:8012'
    contract: dict = field(default_factory=lambda: load_contract())
    ledger: Path = LEDGER_PATH
    ttl: float = 900
    deadline: float = 120
    port: int = 8014

    def __post_init__(self):
        u = urlsplit(self.c3_url)
        if (u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost') or u.username or u.password
                or u.path not in ('', '/') or u.query or u.fragment):
            raise ValueError('C3_BASE_URL must be an HTTP loopback origin')
        if not 1 <= self.scan_cap <= HARD_SCAN_CAP:
            raise ValueError('SKINIVE_SCAN_CAP must be between 1 and 5')
        if self.product_id and not self.product_id.isdigit():
            raise ValueError('SKINIVE_PRODUCT_ID must be numeric')

    @property
    def mode(self):
        return self.contract.get('integration_mode', 'contract_pending')

    @property
    def scan_api(self):
        api = self.contract.get('direct_api')
        return api if isinstance(api, dict) else {}

    @property
    def contract_verified(self):
        # VERIFIED requires a documented scan route AND a confirmed scanner host.
        return (self.contract.get('status') == 'VERIFIED' and self.mode == 'direct_api'
                and https_origin(self.scan_api.get('base_url') or '') is not None)

    @property
    def ready(self):
        return bool(self.enabled and self.widget_key and self.contract_verified)

    @property
    def not_ready_reason(self):
        if not self.enabled:
            return 'provider_disabled'
        if not self.contract_verified:
            return {'widget_sdk': 'provider_widget_only', 'insufficient_access': 'provider_insufficient_access'}.get(
                self.mode, 'provider_contract_pending')
        return 'provider_not_configured'

    @classmethod
    def from_env(cls, contract=None):
        return cls(widget_key=os.getenv('SKINIVE_WIDGET_KEY', ''), api_token=os.getenv('SKINIVE_API_TOKEN', ''),
                   derm_token=os.getenv('SKINIVE_DERM_API_TOKEN', ''),
                   product_id=os.getenv('SKINIVE_PRODUCT_ID', ''),
                   enabled=os.getenv('SKINIVE_ENABLED', '').lower() == 'true',
                   scan_cap=int(os.getenv('SKINIVE_SCAN_CAP', '1')),
                   c3_url=os.getenv('C3_BASE_URL', 'http://127.0.0.1:8012').rstrip('/'),
                   contract=contract if contract is not None else load_contract())


def load_local_env(path):
    """Explicit ignored local file only; allowlisted keys, no expansion/echo."""
    for line in Path(path).read_text(encoding='utf-8-sig').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        k, sep, v = line.partition('=')
        if not sep or k.strip() not in ENV_KEYS:
            raise ValueError('Unsupported local configuration entry')
        os.environ.setdefault(k.strip(), v.strip().strip('"\''))
