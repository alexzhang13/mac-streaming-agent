"""Persistent demo-policy figures and notification review. No model/sensor imports."""
from __future__ import annotations
import argparse
import csv
import html
import json
import math
from pathlib import Path
import re


def rows(path):
    result = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                result.append(json.loads(line))
            except ValueError:
                # A killed process can leave a truncated last append. Do not lose other evidence.
                continue
    return result


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def percentile(values, q):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    return values[int((len(values)-1)*q)] if values else None


def integral(data, field, max_gap=3):
    energy = covered = 0.
    for left, right in zip(data, data[1:]):
        dt = right['timeline_s']-left['timeline_s']
        if 0 < dt <= max_gap and left.get(field) is not None and right.get(field) is not None:
            energy += dt*(left[field]+right[field])/2
            covered += dt
    return (energy if covered else None), covered


def durations(events, start, duration, key, max_gap=None):
    result = {}
    for index, row in enumerate(events):
        end = events[index+1]['ts'] if index+1 < len(events) else start+duration
        if max_gap is not None:
            end = min(end, row['ts']+max_gap)
        dt = max(0, min(end, start+duration)-max(row['ts'], start))
        if dt and row.get(key) is not None:
            result[row[key]] = result.get(row[key], 0)+dt
    return result


def token_set(text):
    return set(re.findall(r'\w+', text.lower()))


def matched_scene(text, scenes):
    """Heuristic source-token recall, exposed for manual review, never a quality score."""
    captured = token_set(text)
    scores = [len(token_set(s['text']) & captured)/max(1, len(token_set(s['text']))) for s in scenes]
    if not scores or max(scores) < .7:
        return None
    best = max(range(len(scores)), key=scores.__getitem__)
    # Near-identical superseding source passages are ambiguous rather than guessed.
    if sum(score >= scores[best]-.05 for score in scores) > 1:
        return None
    return best


def summarize(arm, scenes=()):
    metadata = read(arm/'metadata.json', {})
    duration = metadata.get('duration', 300)
    barrier = read(arm/'start.json', {})
    start = barrier.get('ts')
    data = [r for r in rows(arm/'telemetry.jsonl') if r.get('timeline_s') is not None and 0 <= r['timeline_s'] <= duration]
    # Historical pilot lacks a start barrier; derive only for archived display, not validity.
    if start is None and data:
        start = data[0]['wall_ts']-data[0]['timeline_s']
    start = start or 0
    agent = [r for r in rows(arm/'agent-samples.jsonl') if start <= r['ts'] <= start+duration]
    activities = rows(arm/'activity.jsonl')
    guard = read(arm/'guard.json', {'complete':False, 'stop':'missing completion record'})
    final = read(arm/'worker-final.json', {})
    notes = [r for r in rows(arm/'notifications.jsonl') if start <= r.get('ts', 0) <= start+duration]
    timeline = rows(arm/'timeline.jsonl')
    capture = rows(arm/'captures.jsonl')
    ingestion = rows(arm/'ingestion.jsonl')
    coverage = []
    for scene in timeline:
        index = scene['scene']
        if index >= len(scenes):
            continue
        release = scene.get('ts', start+scene['timeline_s'])
        # Only match after release and before the NEXT release; report missed exposure.
        end = min([s.get('ts', start+s['timeline_s']) for s in timeline if s['scene']>index] or [start+duration])
        c = [r['ts'] for r in capture if release <= r['ts'] < end and matched_scene(r['text'], scenes)==index]
        i = [r['ts'] for r in ingestion if release <= r['ts'] <= start+duration and matched_scene(r['text'], scenes)==index]
        coverage.append(dict(scene=index, release_s=release-start,
            capture_delay_s=min(c)-release if c else None, ingestion_delay_s=min(i)-release if i else None))
    energy, energy_seconds = integral(data, 'system_power_w')
    active_seconds = max(0, min(duration, guard.get('timeline_s', guard.get('elapsed_s', 0))))
    # Ignore samples older than 3s for live point-in-time views. All original samples remain saved.
    progress = []
    cursor = 0
    for index, row in enumerate(agent):
        while cursor+1 < index and agent[cursor+1]['ts'] <= row['ts']-5:
            cursor += 1
        previous = agent[cursor]
        dt = row['ts']-previous['ts']
        if dt >= 1 and 'decode_tokens' in row and 'decode_tokens' in previous:
            progress.append(dict(timeline_s=row['ts']-start,
                wall_tok_s=(row.get('decode_tokens',0)-previous.get('decode_tokens',0))/dt,
                agent_cpu_pct=100*(row.get('cpu_time_s',0)-previous.get('cpu_time_s',0))/dt))
    strategies = durations(agent, start, active_seconds, 'running', max_gap=3)
    total_tokens = final.get('decode_tokens', agent[-1].get('decode_tokens') if agent else None)
    summary = dict(guard=guard, duration_s=duration, observed_s=active_seconds,
        whole_system_energy_j=energy, energy_coverage_s=energy_seconds,
        peak_footprint_gib=max((r.get('process_footprint_gib',0) for r in data), default=None),
        swap_growth_gib=(data[-1]['swap_used_gib']-data[0]['swap_used_gib']) if data else None,
        decode_tokens=total_tokens, wall_tokens_per_s=(total_tokens/active_seconds if total_tokens is not None and active_seconds else None),
        completed_turns=final.get('turns'), interrupted_turns=final.get('interrupted'),
        ingested=final.get('ingested'), notifications=len(notes),
        strategy_seconds=strategies, unobserved_strategy_s=max(0,active_seconds-sum(strategies.values())),
        activity_seconds=durations(agent, start, active_seconds, 'activity', max_gap=3),
        capture_text_matched=sum(c['capture_delay_s'] is not None for c in coverage),
        ingest_text_matched=sum(c['ingestion_delay_s'] is not None for c in coverage), released_scenes=len(timeline),
        coverage=coverage, capture_p95_s=percentile([c['capture_delay_s'] for c in coverage], .95),
        ingestion_p95_s=percentile([c['ingestion_delay_s'] for c in coverage], .95),
        unavailable=[key for key in ('gpu_active_pct','cpu_power_w','gpu_power_w','dram_power_w','fan0_rpm') if not any(r.get(key) is not None for r in data)])
    return summary, dict(data=data, agent=agent, progress=progress, notes=notes, timeline=timeline,
                         coverage=coverage, start=start, duration=duration, activities=activities)


def notification_review(root, records):
    fields = ['arm','id','seconds','title','body','evidence_age_s','source_evidence','focus_evidence','evidence',
              'useful','supported','novel','timely','review_notes']
    with (root/'notification-review.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        for row in records:
            writer.writerow(row)
    rendered = []
    for row in records:
        rendered.append('<article><h2>'+html.escape(f"{row['arm']} · {row['seconds']:.1f}s · {row['title']}")+'</h2><p>'+html.escape(row['body'])+'</p><details><summary>Captured evidence</summary><pre>'+html.escape(row['source_evidence']+'\n'+row['focus_evidence']+'\n'+row['evidence'])+'</pre></details></article>')
    (root/'notifications.html').write_text('<!doctype html><meta charset="utf-8"><title>Saved notifications — review</title><style>body{font:16px system-ui;max-width:1000px;margin:30px auto}article{border-bottom:1px solid #ccc;padding:16px}p,pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>Verbatim notifications</h1><p>Usefulness has not been scored. Review CSV fields are intentionally blank.</p>'+''.join(rendered))


def generate(root):
    from experiments.model_policy.svgplots import panels, COLORS
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    from experiments.opening_night.scenario import SCENES
    arms = sorted(p for p in root.iterdir() if p.is_dir() and (p/'guard.json').exists())
    summary, details, review = {}, {}, []
    synthetic = any(read(p/'metadata.json', {}).get('synthetic') for p in arms)
    for arm in arms:
        s, d = summarize(arm, SCENES); summary[arm.name]=s; details[arm.name]=d
    complete = len(summary)==2 and all(s['guard']['complete'] for s in summary.values())
    title = ('SYNTHETIC VALIDATION — fabricated data' if synthetic else
             'Five-minute demo policy comparison' if complete else
             'INCOMPLETE — no completed matched comparison')
    resources = [('system_power_w','Whole-Mac power (W)'),('cpu_power_w','CPU power (W)'),
        ('gpu_power_w','GPU power (W)'),('dram_power_w','DRAM power (W)'),
        ('mem_ctrl_power_w','Memory controller power (W)'),('host_cpu_pct','Host CPU (%)'),
        ('gpu_active_pct','GPU active (%)'),('pcpu_active_pct','P-core active (%)'),
        ('ecpu_active_pct','E-core active (%)'),('gpu_pstate_weighted','GPU P-state'),
        ('mem_used_gib','Host memory used (GiB)'),('process_footprint_gib','Agent physical footprint (GiB)'),
        ('tree_rss_gib','Agent process-tree RSS (GiB)'),('mem_compressed_gib','Compressed memory (GiB)'),
        ('swap_used_gib','Swap used (GiB)'),('swapout_mbps','Swap-out (MB/s)'),
        ('compress_mbps','Compression (MB/s)'),('decompress_mbps','Decompression (MB/s)'),
        ('swapin_mbps','Swap-in (MB/s)'),('die_temp_max_c','Peak die temperature (°C)'),
        ('fan0_rpm','Fan 0 RPM'),('fan1_rpm','Fan 1 RPM')]
    def label(arm):
        return arm.name+(' [incomplete]' if not summary[arm.name]['guard']['complete'] else '')
    def series(arm, points, suffix='', **kwargs):
        return dict(label=label(arm)+suffix,points=points,color=COLORS[arms.index(arm)%len(COLORS)],**kwargs)
    resource_charts = [dict(title=title_,series=[series(arm,[(r['timeline_s'],r.get(field)) for r in details[arm.name]['data']]) for arm in arms]) for field,title_ in resources]
    work_charts=[]
    for field,title_ in [('decode_tokens','Committed decode tokens'),('prefill_tokens','Committed prefill tokens'),
        ('turns','Completed reasoning turns'),('pending','Pending observations'),('ingested','Ingested observations'),
        ('context','Context tokens'),('cache_bytes','KV/recurrent cache (MiB)')]:
        work_charts.append(dict(title=title_,series=[series(arm,[(r['ts']-details[arm.name]['start'],
            r.get(field)/2**20 if field=='cache_bytes' and r.get(field) is not None else r.get(field)) for r in details[arm.name]['agent']]) for arm in arms]))
    work_charts.append(dict(title='Decode tokens / wall second (5s window)',series=[series(arm,[(r['timeline_s'],r['wall_tok_s']) for r in details[arm.name]['progress']]) for arm in arms]))
    work_charts.append(dict(title='Agent CPU (%; 100 = one core)',series=[series(arm,[(r['timeline_s'],r['agent_cpu_pct']) for r in details[arm.name]['progress']]) for arm in arms]))
    states=['FULL_BURST','ECO_CRUISE','PAUSE_WARM','TRIM_MEMORY','EVICT_COLD']
    strategy_series=[]
    for arm in arms:
        d=details[arm.name]
        strategy_series.extend([series(arm,[(r['ts']-d['start'],states.index(r[field]) if r.get(field) in states else None) for r in d['agent']],f' {field}',dash=field=='recommended') for field in ('running','recommended')])
    work_charts.append(dict(title='Running / recommended strategy',series=strategy_series,step=True,bounds=(0,4),ticks=[(i,f'S{i}') for i in range(5)]))
    for channel,title_ in [('capture_delay_s','Source release → capture (s; text matched)'),('ingestion_delay_s','Source release → ingestion (s; text matched)')]:
        work_charts.append(dict(title=title_,series=[series(arm,[(r['release_s'],r[channel]) for r in details[arm.name]['coverage']],scatter=True) for arm in arms]))
    work_charts.append(dict(title='Capture observation age (s)',series=[series(arm,[(r['ts']-details[arm.name]['start'],(r.get('capture') or {}).get('observation_age_s')) for r in details[arm.name]['agent']]) for arm in arms]))
    activities=['scheduled_wait','idle_response_wait','ingesting','prefill','generation_prefill','decode','reasoning_paced','policy_paused','policy_unloaded','screen_locked','capture_failure']
    work_charts.append(dict(title='Activity (paced includes compute + pacing)',series=[series(arm,[(r['ts']-details[arm.name]['start'],activities.index(r['activity']) if r.get('activity') in activities else None) for r in details[arm.name]['agent']]) for arm in arms],step=True,bounds=(0,10),ticks=[(i,s) for i,s in enumerate(activities)],left=160))
    marker_times=[r.get('scheduled_s', r['timeline_s']) for r in next(iter(details.values()))['timeline']] if details else []
    panels(root/'profile-timeseries.svg',title,resource_charts,markers=marker_times)
    panels(root/'agent-progress.svg',title,work_charts,markers=marker_times)
    ui_series=[];note_series=[]
    for arm in arms:
        d=details[arm.name];start=d['start']
        visible=[r for r in rows(arm/'ui-probes.jsonl') if r.get('visible') and r.get('p95_ms') is not None and 0<=r['wall_ts']-start<=d['duration']]
        summary[arm.name]['visible_ui_probe_samples']=len(visible)
        ui_series.append(series(arm,[(r['wall_ts']-start,r['p95_ms']) for r in visible]))
        note_points=[]
        for note in d['notes']:
            source=note.get('source_evidence') or {};captured=source.get('captured_at')
            age=note['ts']-captured if captured and captured>0 else None
            note_points.append((note['ts']-start,age))
            review.append(dict(arm=arm.name,id=note.get('id'),seconds=note['ts']-start,title=note.get('title',''),
                body=note.get('body',''),evidence_age_s=age,source_evidence=json.dumps(source,ensure_ascii=False),
                focus_evidence=json.dumps(note.get('focus_evidence'),ensure_ascii=False),evidence=json.dumps(note.get('evidence'),ensure_ascii=False)))
        note_series.append(series(arm,note_points,scatter=True))
    panels(root/'ui-notifications.svg',title,[dict(title='Visible UI frame p95 (ms; proxy only)',series=ui_series),dict(title='Notification evidence age (s; not usefulness)',series=note_series)])
    notification_review(root,review)
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    lines=['# '+title,'','Whole-system power; missing channels are unavailable. No notification quality score has been assigned.',
        'Source coverage uses an exposed heuristic (≥70% unique source-token recall, ambiguous matches excluded); inspect raw captures/ingestion.',
        'Decode tokens count committed model steps, including interrupted work; opener/prompt tokens are counted separately. This is not pure kernel throughput.',
        'Energy uses observed adjacent samples ≤3s apart; use coverage seconds. Stopped arms are not equal-duration efficiency comparisons.','',
        '|Arm|Complete|Observed s|Energy J (covered s)|Decode tokens|Tokens/wall s|Turns|Emitted|',
        '|---|---|---:|---|---:|---:|---:|---:|']
    for name,s in summary.items():
        lines.append(f"|{name}|{s['guard']['complete']}|{s['observed_s']:.1f}|{s['whole_system_energy_j']} ({s['energy_coverage_s']:.1f})|{s['decode_tokens']}|{s['wall_tokens_per_s']}|{s['completed_turns']}|{s['notifications']}|")
        if s['guard'].get('stop'):lines.extend(['',f"{name} stop: {s['guard']['stop']}"])
    lines.extend(['','[Resource curves](profile-timeseries.svg) · [Agent progress](agent-progress.svg) · [UI/notifications](ui-notifications.svg) · [Saved notifications](notifications.html) · [Review CSV](notification-review.csv)',
        '', 'Policy lower resource use must be assessed with lost work/coverage and useful notification latency. A quiet S0/S0 result is valid but does not test contention response.'])
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    graph_html=''.join('<h2>'+heading+'</h2>'+ (root/name).read_text() for heading,name in [('Mac resources','profile-timeseries.svg'),('Agent work and policy','agent-progress.svg'),('UI and notifications','ui-notifications.svg')])
    (root/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(title)+'</title><style>body{font:16px system-ui;max-width:1400px;margin:24px auto;padding:12px}svg{width:100%;height:auto}pre{white-space:pre-wrap}a{color:#2563eb}</style><h1>'+html.escape(title)+'</h1><p>Whole-system watts. Gaps/unavailable values are not zeros. Raw records and summary.json remain local. Source coverage is heuristic; frame cadence is not input latency. Review usefulness separately.</p><p><a href="notifications.html">Verbatim notifications</a> · <a href="notification-review.csv">Review CSV</a> · <a href="summary.json">Summary</a></p>'+graph_html)
    return summary


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('root',type=Path)
    generate(p.parse_args().root)

if __name__=='__main__':main()
