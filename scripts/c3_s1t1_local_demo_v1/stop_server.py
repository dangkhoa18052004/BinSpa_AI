"""Stop ONLY this dedicated localhost demo process; leave all other apps alone."""
import argparse
import psutil
from .common import *

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8012);args=parser.parse_args()
    listeners=[c for c in psutil.net_connections(kind='tcp') if c.status==psutil.CONN_LISTEN and c.laddr.port==args.port]
    pids={c.pid for c in listeners if c.pid}
    if not pids:print('No C3 demo server listening on this port.');return
    assert len(pids)==1,'Multiple listeners; no process stopped'
    pid=pids.pop();process=psutil.Process(pid);cmd=process.cmdline()
    assert any('api/candidates/c3_s1t1_local_demo_v1/server.py' in p.replace('\\','/') for p in cmd), 'Listener is not the dedicated C3 demo; no process stopped'
    assert Path(process.cwd()).resolve()==ROOT.resolve(),'Unexpected server workspace; no process stopped'
    process.terminate()
    try:process.wait(timeout=15)
    except psutil.TimeoutExpired:raise RuntimeError('Server has not exited; no other process was touched')
    print('Stopped dedicated C3 demo server PID',pid)

if __name__=='__main__':main()
