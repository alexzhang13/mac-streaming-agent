'use strict';
const workspace = location.pathname === '/workspace';
const $ = id => document.getElementById(id);
let current, editing = false, pending = {}, draftTimer, busy = false;
function esc(value) { return String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
async function post(path, body = {}) {
  const response = await fetch('/api/' + path, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || 'Request failed');
  await refresh();
  return data;
}
function failure(error) {
  if ($('error')) { $('error').textContent = error.message; $('error').hidden = false; }
  else if ($('saved')) $('saved').textContent = 'Not saved: ' + error.message;
}
function renderWorkspace(state) {
  const s = state.scene;
  $('app-name').textContent = s.app;
  $('sender').textContent = s.sender;
  $('subject').textContent = s.subject;
  $('source-text').textContent = s.text;
  document.querySelectorAll('[data-app]').forEach(e => e.classList.toggle('active', e.dataset.app === s.app));
  $('draft-section').hidden = s.app !== 'Event plan';
  document.querySelectorAll('[name]').forEach(input => {
    if (document.activeElement !== input && !(input.name in pending)) input.value = state.draft[input.name] || '';
  });
}
function number(value, suffix = '', decimals = 0) { return value == null ? '—' : Number(value).toFixed(decimals) + suffix; }
function renderControl(state) {
  const reference = state.mode === 'reference';
  const guard = state.guard;
  $('guard-status').textContent = guard ? `Latest model attempt: ${guard.reason}. ${guard.elapsed.toFixed(1)} s; peak sampled footprint ${guard.peak_footprint_mib.toFixed(0)} MiB. A stopped startup does not establish recall quality.` : '';
  $('guard-status').hidden = !guard;
  $('scene-title').textContent = state.scene.title;
  $('connection').textContent = reference ? 'REFERENCE · no model' : state.connection === 'recorded' ? 'LOCAL MODEL · recorded run' : state.connection === 'live' ? 'LOCAL MODEL · connected' : 'LOCAL MODEL · waiting';
  $('connection').classList.toggle('live', state.connection === 'live');
  $('mode').value = state.mode;
  $('observer-title').textContent = reference ? 'Reference assistant' : 'TinyJarvis · actual output';
  $('mode-note').textContent = reference ? 'Deterministic reference workflow. Its notes and suggestions are labelled; no LLM or model metrics are simulated.' : 'Only actual outputs from the isolated agent appear here. Open the capture window separately so the agent cannot read its own monitor.';
  $('play').textContent = state.playing ? 'Pause walkthrough' : 'Play walkthrough';
  $('next').disabled = state.stage === state.total - 1;
  $('restart').disabled = !reference;
  const unavailable = !reference && state.connection !== 'live';
  $('ask').disabled = unavailable;
  $('reset').disabled = unavailable;
  $('play').disabled = !reference;
  $('progress').textContent = `Scene ${state.stage + 1} / ${state.total}`;
  const secs = Math.floor(state.elapsed);
  $('elapsed').textContent = `${Math.floor(secs / 60)}:${String(secs % 60).padStart(2,'0')}`;
  $('scene-track').innerHTML = Array.from({length:state.total}, (_,i) => `<span class="${i === state.stage ? 'current' : i < state.stage ? 'seen' : ''}"></span>`).join('');
  $('reset-status').textContent = state.reset_status || (reference ? `${state.reference_context} reference observations in working context; saved memory is separate.` : 'Reset sends a request to the real agent; success requires acknowledgement.');
  const notes = [...state.notifications].reverse();
  $('notifications').innerHTML = notes.length ? notes.slice(0,4).map(n => `<article class="note"><span class="tag">${reference ? 'REFERENCE RULE' : 'REAL LOCAL MODEL'}</span><h3>${esc(n.title)}</h3><p>${esc(n.body)}</p></article>`).join('') : '<p class="empty">Waiting for a useful observation. No scripted model notification is inserted.</p>';
  $('answer').textContent = state.answer ? `${reference ? 'Reference retrieval' : 'Local model'}: ${state.answer.text}` : '';
  $('calls').innerHTML = state.calls.map(c => `<div class="call">${esc(c.source)} · ${esc(c.tool)} ${esc(c.path || c.query || JSON.stringify(c.args || {}))}</div>`).join('');
  $('memory').innerHTML = state.files.map(f => `<div class="memory-file"><b>${esc(f.path)}</b><pre>${esc(f.text)}</pre></div>`).join('') || '<p class="caption">No saved files yet.</p>';
  const hud = state.hud, m = hud?.metrics, ctx = hud?.context, rt = hud?.runtime, cap = hud?.capture;
  $('ram').textContent = number(m?.agent_footprint_mb, ' MiB');
  $('context').textContent = ctx ? `${ctx.window_tokens.toLocaleString()} / ${ctx.budget_tokens.toLocaleString()}` : '—';
  $('tokens').textContent = number(rt?.main_decode_tokens);
  $('age').textContent = number(cap?.observation_age_s, ' s', 1);
  $('cpu').textContent = number(m?.agent_cpu_pct, '%', 1);
  $('power').textContent = number(m?.system_power_w, ' W', 1);
  $('capture-status').textContent = !reference && state.connection === 'recorded' && !cap ? 'Startup stopped · no capture metrics recorded' : cap ? `Capture ${cap.in_flight ? 'in flight' : 'waiting'} · queue ${cap.queued} · dropped ${cap.dropped}` : reference ? 'Reference mode · model usage not measured' : 'Waiting for capture telemetry';
  $('runtime-status').textContent = rt ? `${rt.tool_calls ?? 0} tool calls · device watts include other apps` : 'Device watts are not model-only watts.';
  const samples = state.samples.filter(s => s.metrics?.agent_footprint_mb != null);
  if (!reference && samples.length > 1) {
    const values = samples.map(s => s.metrics.agent_footprint_mb), top = Math.max(4096, ...values), width = 900;
    const points = values.map((v,i) => `${40 + i/(values.length-1)*(width-50)},${64-v/top*52}`).join(' ');
    $('chart').innerHTML = `<svg viewBox="0 0 900 76" preserveAspectRatio="none" role="img" aria-label="Measured main-process memory over this run; reference line at 4 GiB"><line class="axis" x1="40" y1="12" x2="900" y2="12"/><text x="0" y="16">4 GiB</text><polyline class="spark-line" points="${points}"/></svg>`;
  } else if (!reference && state.guard?.guard_samples?.length > 1) {
    const rows = state.guard.guard_samples, end = Math.max(1, rows.at(-1).elapsed);
    const points = rows.map(s => `${40 + s.elapsed/end*850},${64-s.footprint_bytes/(4*1024**3)*52}`).join(' ');
    $('ram').textContent = `${state.guard.peak_footprint_mib.toFixed(0)} MiB peak`;
    $('chart').innerHTML = `<svg viewBox="0 0 900 76" role="img" aria-label="Supervisor measured startup footprint; stopped by host memory guard"><line class="axis" x1="40" y1="12" x2="900" y2="12"/><text x="0" y="16">4 GiB</text><polyline class="spark-line" points="${points}"/></svg><p class="caption">Supervisor measurements during startup; ${end.toFixed(1)} seconds sampled. No agent-turn metrics were produced.</p>`;
  } else $('chart').innerHTML = '<p class="caption">Real usage appears only when the isolated local agent is connected. Reference mode does not fabricate model metrics.</p>';
  $('run-path').textContent = `Run data: ${state.run_dir}`;
  $('score').innerHTML = state.score ? `<div class="score-card ${state.score.correct === state.score.total ? '' : 'bad'}"><strong>${reference ? 'Reference workflow' : 'Current handover'}: ${state.score.correct} / ${state.score.total} fields correct</strong><div class="score-fields">${Object.entries(state.score.fields).map(([k,v]) => `<span>${v.correct ? '✓' : '○'} ${esc(k)}: ${esc(v.actual || 'blank')}</span>`).join('')}</div></div>` : '';
}
async function refresh() {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch('/api/' + (workspace ? 'workspace' : 'state'), {cache:'no-store'});
    if (!response.ok) throw new Error('Could not read demo state');
    current = await response.json();
    workspace ? renderWorkspace(current) : renderControl(current);
  } catch(error) { failure(error); }
  finally { busy = false; }
}
if (workspace) {
  document.querySelectorAll('[name]').forEach(input => input.addEventListener('input', () => {
    pending[input.name] = input.value;
    clearTimeout(draftTimer);
    draftTimer = setTimeout(async () => {
      const values = pending; pending = {};
      try { await post('draft', values); $('saved').textContent = 'Saved locally.'; } catch(error) { pending = {...values, ...pending}; failure(error); }
    }, 300);
  }));
} else {
  $('play').onclick = () => post("play", {playing:!current.playing, period:3}).catch(failure);
  $('next').onclick = () => post('advance').catch(failure);
  $('restart').onclick = () => post('restart').catch(failure);
  $('mode').onchange = () => post('mode', {mode:$('mode').value}).catch(failure);
  $('reset').onclick = () => post('reset-context').catch(failure);
  $('ask').onclick = () => post('ask', {question:$('question').value}).catch(failure);
  $('export').onclick = () => post('export').catch(failure);
}
refresh();
setInterval(refresh, 1000);
