import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import psutil
from scripts.skin_multicondition_v1 import common


class LockTests(unittest.TestCase):
    def test_live_owner_rejected_and_release(self):
        with tempfile.TemporaryDirectory() as d,patch.object(common,'RUNS',Path(d)),patch.object(common,'command',return_value={'exit_code':0,'stdout':'','stderr':''}):
            with common.gpu_lock('owner'):
                with self.assertRaises(RuntimeError):
                    with common.gpu_lock('second'):pass
            self.assertFalse((Path(d)/'gpu.lock').exists())

    def test_pid_reuse_stale_archived_and_external_gpu_rejected(self):
        with tempfile.TemporaryDirectory() as d,patch.object(common,'RUNS',Path(d)),patch.object(common,'command',return_value={'exit_code':0,'stdout':'','stderr':''}):
            p=Path(d)/'gpu.lock'
            p.write_text(json.dumps(dict(pid=os.getpid(),process_created=psutil.Process().create_time()-100)))
            with common.gpu_lock('new'):pass
            self.assertEqual(len(list(Path(d).glob('gpu.stale.*.json'))),1)
            with patch.object(common,'command',return_value={'exit_code':0,'stdout':'123, external_training.exe','stderr':''}):
                with self.assertRaises(RuntimeError):
                    with common.gpu_lock('blocked'):pass


if __name__=='__main__':unittest.main()
