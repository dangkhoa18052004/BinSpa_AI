"""Shared sanitized error type for the Skinive gateway."""
from .receipts import safe_code, safe_note


class SafeError(Exception):
    """Only fixed codes leave the gateway; provider details are bounded/filtered."""

    def __init__(self, code, scan_known=False, uncertain=False, provider_code=None, provider_note=None,
                 http_status=None, receipt_id=None):
        self.code, self.scan_known, self.uncertain = code, scan_known, uncertain
        self.provider_code = safe_code(provider_code)
        self.provider_note = safe_note(provider_note)
        self.http_status = http_status
        self.receipt_id = receipt_id
        super().__init__(code)
