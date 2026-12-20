"""Stop only the gateway process owned by this exact workspace."""
import argparse
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = Path(__file__).with_name('server.py').resolve()


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    listeners = [c for c in psutil.net_connections('tcp') if c.status == psutil.CONN_LISTEN and c.laddr.port == 8014]
    if not listeners:
        print('Gateway 8014 is not running.')
        return
    for c in listeners:
        process = psutil.Process(c.pid)
        cwd = Path(process.cwd()).resolve()
        args = process.cmdline()
        scripts = [Path(a) if Path(a).is_absolute() else cwd/a for a in args[1:] if a.endswith('.py')]
        if cwd != ROOT or SCRIPT not in [p.resolve() for p in scripts] or process.name().lower() != 'python.exe':
            raise SystemExit('Refusing to stop an unrelated process on 8014.')
        process.terminate()
        process.wait(timeout=10)
        print('Stopped workspace gateway only; C3 8012 is separate.')


if __name__ == '__main__':
    main()
