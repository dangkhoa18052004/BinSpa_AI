"""Operator reconciliation of ONE reserved/uncertain receipt against Skinive Usage.

Run only after checking Dashboard > Usage & feedback (or GET /usage). It never
calls Skinive, never decreases `attempts`, never deletes history; it records
the operator's evidence and closes the receipt so the next scan is unblocked.

  python api/candidates/c3_skinive_demo_v1/reconcile_receipt.py --list
  python api/candidates/c3_skinive_demo_v1/reconcile_receipt.py --receipt <32-hex> \
      --usage-actual 1 --evidence "dashboard usage 2026-11-25: 1 widget scan"
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.candidates.c3_skinive_demo_v1.config import LEDGER_PATH
from api.candidates.c3_skinive_demo_v1.receipts import Ledger, safe_note


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list', action='store_true')
    p.add_argument('--receipt')
    p.add_argument('--usage-actual', type=int, choices=(0, 1))
    p.add_argument('--evidence')
    a = p.parse_args()
    led = Ledger(LEDGER_PATH)
    if a.list or not a.receipt:
        print(json.dumps(led.summary(5), indent=2, ensure_ascii=False))
        return
    row = led.get(a.receipt)
    if not row:
        raise SystemExit('receipt_unknown')
    if row['status'] not in ('reserved', 'uncertain'):
        raise SystemExit(f"receipt already {row['status']}; nothing to reconcile")
    if a.usage_actual is None or not a.evidence or len(a.evidence.strip()) < 10:
        raise SystemExit('--usage-actual and a concrete --evidence note are required')
    led.update(a.receipt, status='error', usage_actual=a.usage_actual,
               event='reconciled_by_operator ' + (safe_note(a.evidence) or '')[:80])
    print('Reconciled; attempts unchanged. Do not resend automatically.')


if __name__ == '__main__':
    main()
