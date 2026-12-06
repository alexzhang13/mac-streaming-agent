"""Exercise the actual running app through source releases; never loads a model or supplies answers."""
import argparse
import json
from pathlib import Path
import time
import urllib.request


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    root = args.run_dir
    def api(action, body=None):
        req = urllib.request.Request(args.url + '/api/' + action, data=json.dumps(body or {}).encode(), headers={'Content-Type':'application/json'})
        return json.load(urllib.request.urlopen(req, timeout=5))
    def state():
        return json.load(urllib.request.urlopen(args.url+'/api/state', timeout=5))
    def history():
        return '\n'.join(p.read_text() for p in (root/'agent/memory/log').rglob('*.md')).casefold()
    def wait_for(check, label, timeout=30):
        start = time.monotonic()
        while time.monotonic()-start < timeout:
            if check():
                print(label, 'confirmed', flush=True)
                return
            time.sleep(.3)
        raise RuntimeError('Not confirmed: ' + label)
    api('mode', {'mode':'live'})
    wait_for(lambda:'18:30' in history(), 'venue source captured')
    time.sleep(10)
    markers=['poster', '18:40', '340', 'mara', 'handover draft']
    for stage, marker in enumerate(markers,1):
        api('advance')
        wait_for(lambda:marker in history(), f'scene {stage+1} captured: {marker}')
        time.sleep(12)
    api('reset-context')
    wait_for(lambda:'acknowledged' in (state().get('reset_status') or ''), 'real context reset')
    api('advance')
    wait_for(lambda:'memory check' in history(), 'memory-check source captured')
    api('ask', {'question':"Use search/read on your saved evidence. Who has the venue keys now, when does the loading dock close, and what is the final AV total? Was the courier phone number supplied? Write a concise final handover to topics/opening-night.md, distinguishing superseded facts, and answer with source references. Do not guess missing information."})
    wait_for(lambda:(state().get('answer') or {}).get('text','').startswith('Waiting') is False, 'real retrieval answer', timeout=90)
    api('advance')
    api('export')
    print(json.dumps(state().get('answer'), indent=2), flush=True)

if __name__ == '__main__':
    main()
