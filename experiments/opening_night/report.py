"""Portable, offline evidence report. No network calls or executable content."""
from html import escape
from pathlib import Path


def write_report(path: Path, state: dict):
    def e(value):
        return escape(str(value if value is not None else '—'))
    guard = state.get('guard') or {}
    rows = guard.get('guard_samples', [])
    graph = ''
    if rows:
        end = max(1, rows[-1]['elapsed'])
        points = ' '.join(f"{50+r['elapsed']/end*800:.1f},{170-r['footprint_bytes']/(4*1024**3)*150:.1f}" for r in rows)
        graph = f'<svg viewBox="0 0 880 200" role="img" aria-label="Sampled process footprint during startup"><path d="M50 20H850" stroke="#bbb"/><text x="0" y="22">4 GiB</text><polyline points="{points}" fill="none" stroke="#4657d9" stroke-width="3"/><text x="50" y="195">0 seconds</text><text x="760" y="195">{end:.1f} seconds</text></svg>'
    notes = ''.join(f'<article><small>{e(n.get("source", state["mode"]))}</small><h3>{e(n.get("title"))}</h3><p>{e(n.get("body"))}</p></article>' for n in state['notifications'])
    calls = ''.join(f'<li>{e(c)}</li>' for c in state['calls'])
    files = ''.join(f'<details><summary>{e(f["path"])}</summary><pre>{e(f["text"])}</pre></details>' for f in state['files'])
    draft = ''.join(f'<tr><th>{e(k)}</th><td>{e(v)}</td></tr>' for k,v in state['draft'].items())
    score = state.get('score')
    answer = state.get('answer') or {}
    html = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Opening Night · recorded evidence</title>
<style>body{{font:17px/1.6 system-ui;background:#f3f5fa;color:#182235;max-width:1000px;margin:40px auto;padding:24px}}h1{{font-size:42px}}article,section{{background:white;border:1px solid #dce1eb;border-radius:16px;padding:24px;margin:20px 0}}small{{color:#546079}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}svg{{width:100%}}th,td{{text-align:left;padding:6px 24px 6px 0}}li{{overflow-wrap:anywhere}}</style>
<h1>Opening Night</h1><p>Offline evidence record · {e(state['mode'])} workflow · scene {state['stage']+1}/{state['total']}.</p>
<p>Reference output is deterministic and does not measure LLM quality. A stopped model startup establishes no recall result. No model metrics are fabricated.</p>
<section><h2>Actual model attempt</h2><p>{e(guard.get('reason','No model attempt recorded'))} · elapsed {guard.get('elapsed',0):.2f} s · peak sampled footprint {guard.get('peak_footprint_mib',0):.1f} MiB.</p>{graph}<p>The supervisor samples physical footprint. Whole-device memory pressure can stop the run before the process cap. No agent turns or recall result were produced by this stopped startup.</p></section>
<section><h2>Visible source</h2><h3>{e(state['scene']['subject'])}</h3><pre>{e(state['scene']['text'])}</pre></section>
<section><h2>Handover</h2><table>{draft}</table><p>{e(str(score['correct'])+' / '+str(score['total'])+' fields correct' if score else 'Not yet graded')}</p></section>
<h2>Labelled assistant output</h2>{notes}<section><h2>Retrieval answer</h2><p>{e(answer.get('text','No answer recorded'))}</p><h3>Actual workflow calls</h3><ul>{calls}</ul>{files}</section>
<p>Run files: {e(state['run_dir'])}. To replay the interactive walkthrough, start the local server using the command in the demo README.</p></html>'''
    path.write_text(html)
