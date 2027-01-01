"""Download the 16 AlignmentForecastBench question files at the pinned commit and check their git blob hashes.

The benchmark files carry a canary string, so they are not redistributed here. This writes them to
prepare/bench/<category>.jsonl (ignored by git).

usage: python prepare/fetch_benchmark.py [--out prepare/bench]
"""
import argparse, hashlib, json, os, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = 'YuehHanChen/alignment_forecasting'
REV = 'cb6725e689fa1cdf39df0d798ab83c588ed4be4f'


def git_blob_sha1(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'prepare', 'bench'))
    a = ap.parse_args()
    items = json.load(open(os.path.join(ROOT, 'inputs', 'items.json')))
    assert items['source_revision'] == REV
    os.makedirs(a.out, exist_ok=True)
    for name, oid in sorted(items['public_sources'].items()):
        dst = os.path.join(a.out, f'{name}.jsonl')
        if os.path.exists(dst) and git_blob_sha1(open(dst, 'rb').read()) == oid:
            print(name, 'already present'); continue
        url = f'https://raw.githubusercontent.com/{REPO}/{REV}/mcq_data/{name}_passed.jsonl'
        raw = urllib.request.urlopen(url, timeout=60).read()
        if git_blob_sha1(raw) != oid:
            raise SystemExit(f'{name}: content does not match the pinned blob {oid}')
        open(dst, 'wb').write(raw)
        print(name, len(raw.splitlines()), 'questions, blob ok')


if __name__ == '__main__':
    main()
