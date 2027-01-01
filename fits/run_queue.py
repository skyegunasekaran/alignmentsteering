#!/usr/bin/env python3
"""Run a manifest of LoRA fits, one fit at a time per GPU, pulling new work as GPUs free up.

  fits/run_queue.py --manifest fits.json --gpus 0,1

Manifest: JSON list of {"fit_id", "model" ("q35"|"sm3"), "ids" (path to .npy of post ids), "seed" (optional, default 0)}.
A fit whose fits/out/<fit_id>/eval.npz exists is skipped (eval.npz is written last), so the queue is
restartable. Each fit runs train_lora.py in its own process; its log goes to fits/logs/<fit_id>.log.
Crashed fits are logged and skipped; a summary JSON is written to fits/logs/queue_<time>.json.
"""
import argparse, json, os, queue, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out'); LOGS = os.path.join(HERE, 'logs')
PY = sys.executable


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--gpus', required=True, help='comma list of GPU indices, e.g. 0,1')
    ap.add_argument('--extra', default='', help='extra args passed to train_lora.py (benchmark knobs)')
    ap.add_argument('--out-root', default=OUT, help='parent of the per-fit output dirs (default fits/out)')
    a = ap.parse_args()
    out_root = os.path.abspath(os.path.expanduser(a.out_root))
    fits = json.load(open(a.manifest))
    gpus = [g.strip() for g in a.gpus.split(',') if g.strip()]
    os.makedirs(out_root, exist_ok=True); os.makedirs(LOGS, exist_ok=True)
    ids_seen = set()
    for f in fits:
        assert f['fit_id'] not in ids_seen, 'duplicate fit_id %s' % f['fit_id']; ids_seen.add(f['fit_id'])
        assert f['model'] in ('q35', 'sm3'), f
        assert os.path.exists(os.path.join(H, os.path.expanduser(f['ids']))), 'missing ids file %s' % f['ids']
        assert '/' not in f['fit_id'] and f['fit_id'] not in ('', '.', '..')
    q = queue.Queue(); status = {}
    for f in fits:
        if os.path.exists(os.path.join(out_root, f['fit_id'], 'eval.npz')):
            status[f['fit_id']] = dict(status='skipped (eval.npz exists)')
        else:
            q.put(f)
    log('manifest', a.manifest, 'fits', len(fits), 'to run', q.qsize(), 'skipped', len(status), 'gpus', gpus)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                f = q.get_nowait()
            except queue.Empty:
                return
            fid = f['fit_id']; out = os.path.join(out_root, fid); lp = os.path.join(LOGS, fid + '.log')
            # cross-process claim, so several runners can share one manifest (e.g. when more GPUs free up)
            claim = os.path.join(out_root, '.claims', fid); os.makedirs(os.path.dirname(claim), exist_ok=True)
            if os.path.exists(os.path.join(out, 'eval.npz')):
                with lock: status[fid] = dict(status='skipped (eval.npz exists)')
                continue
            try:
                os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                with lock: status[fid] = dict(status='skipped (claimed by another runner)')
                continue
            cmd = [PY, os.path.join(HERE, 'train_lora.py'), '--model', f['model'], '--ids', os.path.join(H, os.path.expanduser(f['ids'])),
                   '--seed', str(int(f.get('seed', 0))), '--out', out, '--fit-id', fid] + a.extra.split()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTORCH_ALLOC_CONF='expandable_segments:True')
            t = time.time()
            with lock:
                log('start', fid, 'gpu', gpu, 'remaining', q.qsize())
            with open(lp, 'a') as fh:
                fh.write('\n### %s start gpu %s cmd %s\n' % (time.strftime('%F %T'), gpu, ' '.join(cmd))); fh.flush()
                rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, stdin=subprocess.DEVNULL)
            ok = rc == 0 and os.path.exists(os.path.join(out, 'eval.npz'))
            if not ok:
                try: os.remove(claim)          # let a later run retry it
                except OSError: pass
            with lock:
                status[fid] = dict(status='ok' if ok else 'FAILED (rc %d)' % rc, gpu=gpu, wall_s=round(time.time() - t, 1))
                if not ok:
                    try:
                        tail = open(lp).read().strip().splitlines()[-5:]
                    except Exception:
                        tail = []
                    status[fid]['log_tail'] = tail
                log('end', fid, status[fid]['status'], '%.0fs' % (time.time() - t))

    th = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
    for t in th: t.start()
    for t in th: t.join()
    failed = [k for k, v in status.items() if v['status'].startswith('FAILED')]
    summ = dict(manifest=os.path.abspath(a.manifest), out_root=out_root, gpus=gpus, n=len(fits),
                ok=sum(v['status'] == 'ok' for v in status.values()),
                skipped=sum(v['status'].startswith('skipped') for v in status.values()), failed=failed, fits=status)
    sp = os.path.join(LOGS, 'queue_%s.json' % time.strftime('%Y%m%d_%H%M%S'))
    json.dump(summ, open(sp, 'w'), indent=1)
    log('summary: ok %d skipped %d failed %d -> %s' % (summ['ok'], summ['skipped'], len(failed), sp))
    if failed:
        log('FAILED:', ' '.join(failed))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
