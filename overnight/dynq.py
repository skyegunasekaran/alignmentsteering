"""Dynamic fit queue: one worker per GPU. Before every pick the worker re-reads the manifest, so fits can be added or
re-prioritised while it runs. Same conventions as fits/run_queue.py: a fit is done when fits/out/<fit>/eval.npz
exists; fits/out/.claims/<fit> (O_EXCL) marks it taken; logs in fits/logs/<fit>.log; a failed fit's claim
is removed and the failure counted in overnight/failures/<fit> (a fit is skipped after 2 failures).
usage: dynq.py --manifest master.json --gpu 3      Stops when overnight/STOP exists; idles (re-checks every 60 s)
when nothing is runnable."""
import os, sys, json, time, argparse, subprocess, socket
H = (os.environ.get('AS_ROOT') or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + '/'; OUT = H + 'fits/out/'; LOGS = H + 'fits/logs/'; FAIL = H + 'overnight/failures/'
PY = sys.executable; TRAIN = H + 'fits/train_lora.py'
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--gpu', required=True); a = ap.parse_args()
for d in (OUT + '.claims', LOGS, FAIL): os.makedirs(d, exist_ok=True)
def log(*x): print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'gpu', a.gpu, *x, flush=True)
def fails(fid):
    try: return int(open(FAIL + fid).read())
    except Exception: return 0
while not os.path.exists(H + 'overnight/STOP'):
    try: fits = json.load(open(a.manifest))
    except Exception as e: log('manifest unreadable', e); time.sleep(30); continue
    job = None
    for f in fits:
        fid = f['fit_id']
        if os.path.exists(OUT + fid + '/eval.npz') or os.path.exists(OUT + '.claims/' + fid) or fails(fid) >= 2: continue
        if not os.path.exists(os.path.join(H, os.path.expanduser(f['ids']))): continue
        try: fd = os.open(OUT + '.claims/' + fid, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError: continue
        os.write(fd, f'{socket.gethostname()} gpu {a.gpu} pid {os.getpid()} {time.time():.0f}\n'.encode()); os.close(fd); job = f; break
    if job is None: time.sleep(60); continue
    fid = job['fit_id']; t = time.time(); log('start', fid)
    cmd = [PY, TRAIN, '--model', job['model'], '--ids', os.path.join(H, os.path.expanduser(job['ids'])), '--seed', str(int(job.get('seed', 0))),
           '--out', OUT + fid, '--fit-id', fid]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTORCH_ALLOC_CONF='expandable_segments:True')
    with open(LOGS + fid + '.log', 'a') as lf: rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if rc == 0 and os.path.exists(OUT + fid + '/eval.npz'): log('done', fid, '%.0fs' % (time.time() - t))
    else:
        open(FAIL + fid, 'w').write(str(fails(fid) + 1)); os.remove(OUT + '.claims/' + fid); log('FAILED', fid, 'rc', rc)
log('STOP file found; exiting')
