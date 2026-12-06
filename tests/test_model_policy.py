"""Experiment checks using fake clocks/processes/sensors and fabricated records only."""
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

from experiments.model_policy import profile
from experiments.model_policy.instrumentation import WorkMeter
from experiments.model_policy.protocol import (activity, arm_complete, atomic_json,
    guard_reason, model_processes_from_ps, schedule)
from experiments.model_policy.report import integral, matched_scene, summarize


def test_all_25_scenes_fit_exact_five_minute_window():
    plan=schedule(25)
    assert len(plan)==25
    assert [r['scheduled_s'] for r in plan]==list(range(0,300,12))
    assert plan[-1]=={'scene':24,'scheduled_s':288}
    with pytest.raises(ValueError): schedule(0)


def test_overlap_detects_python_app_and_versioned_python_but_not_shell_or_supervisor():
    output='''1 /usr/bin/python3 python3 -m core.agent --with-llm --full-blast
2 /Applications/Python.app/Contents/MacOS/Python Python -m core.agent --with-llm
3 /bin/zsh zsh -c python -m core.agent --with-llm
4 /usr/bin/python3.14 python3.14 experiments/model_policy/profile.py --worker
5 /usr/bin/python3 python3 experiments/model_policy/profile.py --mode full
6 /usr/bin/python3 python3 -m experiments.opening_night.agent_run
7 /usr/bin/python3 python3 -m core.agent --no-screen
'''
    assert [r['pid'] for r in model_processes_from_ps(output)]==[1,2,4,6]
    assert [r['pid'] for r in model_processes_from_ps(output, exclude=(2,))]==[1,4,6]


def test_guard_fails_closed_and_uses_actual_host_ram():
    sample=dict(pressure=1,mem_used_gib=28,swap_used_gib=1,tree_rss_gib=2,process_footprint_gib=2)
    kwargs=dict(memory_limit=3,total_gib=32,initial_swap=1,swapping=0)
    assert guard_reason(sample,**kwargs) is None
    assert guard_reason({**sample,'mem_used_gib':31.5},**kwargs)=='less than 1 GiB host headroom'
    assert guard_reason({**sample,'pressure':2},**kwargs)=='host memory pressure'
    assert guard_reason({**sample,'swap_used_gib':2},**kwargs)=='host swap guard'
    assert guard_reason({**sample,'process_footprint_gib':3.1},**kwargs)=='model memory limit'
    assert guard_reason({**sample,'pressure':None},**kwargs)=='missing safety telemetry'
    assert guard_reason({**sample,'die_temp_max_c':85},**kwargs)=='thermal guard'


def test_pauses_override_reasoning_but_idle_is_separate_from_no_work():
    assert activity('PAUSE_WARM','decode')=='policy_paused'
    assert activity('EVICT_COLD','decode')=='policy_unloaded'
    assert activity('ECO_CRUISE','decode')=='reasoning_paced'
    assert activity('FULL_BURST','waiting',idle=True)=='idle_response_wait'
    assert activity('FULL_BURST','waiting')=='scheduled_wait'
    assert activity('FULL_BURST','decode',failed=True)=='capture_failure'


def test_success_requires_clean_worker_full_duration_and_all_scenes():
    kw=dict(stop=None,worker_exit=0,final={'complete':True},elapsed=300,duration=300,released=24,count=25)
    assert arm_complete(**kw)
    for patch in ({'worker_exit':1},{'released':7},{'elapsed':299},{'stop':'pressure'},{'final':{}}):
        assert not arm_complete(**{**kw,**patch})


def test_stream_meter_counts_committed_tokens_even_when_turn_interrupted():
    calls=[]; ingested=[]
    meter=WorkMeter(lambda: calls.append(meter.stage),ingested.append)
    class Stream:
        def _feed(self,tokens): meter.pace(len(tokens))
        def feed(self,text): self._feed([1,2,3])
        def respond(self,fail=False):
            self._feed([10,11])  # assistant opener: prefill
            self._feed([12])    # committed decode token
            meter.pace(3)       # accepted speculative tokens
            yield 'text'
            if fail: raise RuntimeError('interrupted')
    stream=Stream();meter.install(stream);meter.install(stream)
    stream.feed('[OBS one] source')
    assert meter.ingested==1 and len(ingested)==1
    assert meter.prefill_tokens==3 and meter.decode_tokens==0
    with pytest.raises(RuntimeError): list(stream.respond(fail=True))
    assert meter.prefill_tokens==5 and meter.decode_tokens==4
    assert meter.stage=='waiting'
    assert 'generation_prefill' in calls and 'decode' in calls


def test_energy_does_not_bridge_missing_or_long_sample_gaps():
    data=[dict(timeline_s=0,p=10),dict(timeline_s=1,p=20),dict(timeline_s=5,p=30),dict(timeline_s=6,p=None)]
    assert integral(data,'p')==(15,1)
    assert integral([dict(timeline_s=0,p=None)],'p')==(None,0)


def test_source_matching_excludes_ambiguous_supersession():
    scenes=[{'text':'dock closes at 1830 old time'}, {'text':'dock closes at 1815 new time'}]
    assert matched_scene('dock closes at 1815 new time',scenes)==1
    assert matched_scene('dock closes at 1830 old time dock closes at 1815 new time',scenes) is None


def install_fake_run(monkeypatch,tmp_path,*,crash=False,pressure=False,wrong_server=False):
    clock=SimpleNamespace(now=0.)
    monkeypatch.setattr(profile.time,'monotonic',lambda:clock.now)
    monkeypatch.setattr(profile.time,'time',lambda:1000+clock.now)
    monkeypatch.setattr(profile.time,'sleep',lambda seconds:setattr(clock,'now',clock.now+seconds))
    args=SimpleNamespace(out=tmp_path/'arm',mode='full',window_id=99,url='http://unused',duration=300,
                         model='mlx-community/Qwen3.5-4B-MLX-4bit',model_path=tmp_path/'model',memory_limit=3,server_run_dir=tmp_path/'server')
    metric=SimpleNamespace(pressure_level=1,mem_headroom_gib=8,mem_total_gib=24,swap_used_gib=1,to_dict=lambda:{'test':True})
    class Sensors:
        def __enter__(self):return self
        def __exit__(self,*_):pass
        def sample(self):return metric
    class Monitor:
        def __init__(self,**_):pass
        def close(self):pass
        def sample(self,label):
            # asdict must receive an actual dataclass, supplied below.
            return Sample(2 if pressure and clock.now>10 else 1)
    from dataclasses import dataclass
    @dataclass
    class Sample:
        pressure:int=1
        mem_used_gib:float=16
        swap_used_gib:float=1
        swapout_mbps:float=0
        die_temp_max_c:float=40
        system_power_w:float=10
    monkeypatch.setitem(sys.modules,'core.monitor',SimpleNamespace(SensorMonitor=Sensors))
    monkeypatch.setitem(sys.modules,'core.monitor.memory',SimpleNamespace(process_bytes=lambda pid:2*2**30))
    monkeypatch.setitem(sys.modules,'experiments.study.telemetry',SimpleNamespace(SystemMonitor=Monitor))
    monkeypatch.setitem(sys.modules,'experiments.env.guarded_live_run',SimpleNamespace(tree_rss_gib=lambda pid:2))
    stage=SimpleNamespace(value=0)
    def api(url,action,body=None):
        if action=='state':return dict(run_dir=str(tmp_path/'wrong' if wrong_server else args.server_run_dir),mode='reference',stage=0,total=25)
        if action=='workspace':return dict(stage=stage.value)
        if action=='advance':stage.value+=1
        return {}
    monkeypatch.setattr(profile,'api',api)
    monkeypatch.setattr(profile,'model_processes',lambda exclude=():[])
    processes=[]
    class Process:
        def __init__(self,*cmd,**kwargs):
            assert kwargs['start_new_session'] is True
            assert 'load_worker' not in str(cmd)
            self.pid=22222;self.returncode=None;processes.append(self)
            atomic_json(args.out/'ready.json',{})
        def poll(self):
            barrier=args.out/'start.json'
            if crash and clock.now>20:self.returncode=1
            if barrier.exists() and clock.now>=json.loads(barrier.read_text())['monotonic']+300:
                atomic_json(args.out/'worker-final.json',{'complete':True})
                self.returncode=0
            return self.returncode
    monkeypatch.setattr(profile.subprocess,'Popen',Process)
    monkeypatch.setattr(profile,'stop_group',lambda proc:None)
    return args,processes


def test_supervisor_simulates_complete_five_minute_replay_without_real_processes(monkeypatch,tmp_path):
    args,procs=install_fake_run(monkeypatch,tmp_path)
    assert profile.supervise(args)==0
    timeline=[json.loads(l) for l in (args.out/'timeline.jsonl').read_text().splitlines()]
    assert len(procs)==1  # no synthetic foreground worker
    assert [r['scene'] for r in timeline]==list(range(25))
    assert all(abs(r['timeline_s']-r['scheduled_s'])<.02 for r in timeline)
    assert json.loads((args.out/'guard.json').read_text())['complete'] is True


@pytest.mark.parametrize('option,reason',[('crash','worker exited'),('pressure','host memory pressure'),('wrong_server','fresh dedicated')])
def test_supervisor_records_failed_arms(monkeypatch,tmp_path,option,reason):
    args,_=install_fake_run(monkeypatch,tmp_path,**{option:True})
    assert profile.supervise(args)==2
    guard=json.loads((args.out/'guard.json').read_text())
    assert guard['complete'] is False and reason in guard['stop']


def test_reused_arm_refused_without_modification(monkeypatch,tmp_path):
    args,_=install_fake_run(monkeypatch,tmp_path)
    args.out.mkdir();atomic_json(args.out/'ready.json',{'old':True})
    with pytest.raises(FileExistsError):profile.supervise(args)
    assert json.loads((args.out/'ready.json').read_text())=={'old':True}


def write_jsonl(path,data):
    path.write_text(''.join(json.dumps(r)+'\n' for r in data))


def synthetic_pair(root):
    for name,power,tokens in [('full',40,500),('adaptive',20,200)]:
        arm=root/name;arm.mkdir(parents=True)
        atomic_json(arm/'metadata.json',{'duration':300,'synthetic':True})
        atomic_json(arm/'start.json',{'ts':1000,'monotonic':0})
        atomic_json(arm/'guard.json',{'complete':True,'timeline_s':300,'stop':None})
        atomic_json(arm/'worker-final.json',{'complete':True,'decode_tokens':tokens,'turns':10,'ingested':2})
        write_jsonl(arm/'telemetry.jsonl',[dict(timeline_s=t,wall_ts=1000+t,system_power_w=power,
                    swap_used_gib=1,process_footprint_gib=2,mem_used_gib=18) for t in range(301)])
        write_jsonl(arm/'agent-samples.jsonl',[dict(ts=1000+t,decode_tokens=t*tokens/300,prefill_tokens=t*3,
            turns=t//30,context=100+t,pending=0,cache_bytes=1024,running='FULL_BURST' if name=='full' else 'ECO_CRUISE',
            activity='decode' if name=='full' else 'reasoning_paced',cpu_time_s=t/10) for t in range(301)])
        write_jsonl(arm/'notifications.jsonl',[dict(ts=1010,id='test',title='Synthetic notification',body='<script>sample</script>',
            evidence=[{'text':'fabricated evidence'}],source_evidence={'captured_at':1005,'text':'fabricated evidence'})])
        write_jsonl(arm/'ui-probes.jsonl',[dict(wall_ts=1001,visible=True,p95_ms=16.7),dict(wall_ts=1002,visible=False,p95_ms=200)])
    return root


def test_synthetic_reporting_preserves_notifications_and_labels_preview(tmp_path):
    from experiments.model_policy.report import generate
    root=synthetic_pair(tmp_path)
    summary=generate(root)
    assert summary['full']['whole_system_energy_j']==12000
    assert summary['adaptive']['whole_system_energy_j']==6000
    assert summary['full']['decode_tokens']==500
    assert summary['full']['visible_ui_probe_samples']==1
    assert 'SYNTHETIC' in (root/'report.md').read_text()
    assert '&lt;script&gt;sample&lt;/script&gt;' in (root/'notifications.html').read_text()
    assert '<script>sample</script>' in (root/'notification-review.csv').read_text()
    for file in ['profile-timeseries.svg','agent-progress.svg','ui-notifications.svg']:
        assert (root/file).stat().st_size>1000


def test_prepare_freezes_without_launching_and_rejects_tampering(monkeypatch,tmp_path):
    from experiments.model_policy import run_pair
    root=tmp_path/'repo';root.mkdir()
    (root/'core').mkdir();(root/'core/code.py').write_text('pass\n')
    for binary in run_pair.BINARIES:
        path=root/binary;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'test executable')
    model=tmp_path/'model';model.mkdir();weight=model/'model.safetensors';weight.write_bytes(b'fake')
    snapshot=dict(revision='a'*40,path=str(model),files={'model.safetensors':dict(size=4,mtime_ns=weight.stat().st_mtime_ns,resolved=str(weight.resolve()))})
    monkeypatch.setattr(run_pair,'ROOT',root)
    monkeypatch.setattr(run_pair,'cached_model',lambda:snapshot)
    monkeypatch.setattr(run_pair.subprocess,'Popen',lambda *a,**kw:pytest.fail('prepare started a process'))
    out=tmp_path/'prepared';manifest=run_pair.prepare(out)
    assert manifest['workload']=='demo-only' and len(manifest['schedule'])==25
    assert manifest['duration']==300
    assert run_pair.verify_frozen(out)['source_digest']==manifest['source_digest']
    assert not (out/'arms').exists()
    with pytest.raises(FileExistsError):run_pair.prepare(out)
    (out/'source/core/code.py').write_text('changed\n')
    with pytest.raises(ValueError,match='Frozen file changed'):run_pair.verify_frozen(out)


def test_report_marks_missing_and_stopped_runs_incomplete(tmp_path):
    from experiments.model_policy.report import generate
    arm=tmp_path/'full';arm.mkdir()
    atomic_json(arm/'guard.json',{'complete':False,'stop':'memory guard','timeline_s':10})
    result=generate(tmp_path)
    assert result['full']['whole_system_energy_j'] is None
    assert result['full']['decode_tokens'] is None
    assert result['full']['guard']['complete'] is False
    assert 'INCOMPLETE' in (tmp_path/'report.md').read_text()
    assert 'Unavailable / no samples' in (tmp_path/'profile-timeseries.svg').read_text()


@pytest.mark.parametrize('fail_first',[False,True])
def test_pair_orchestration_owns_all_children_and_stops_after_failed_arm(monkeypatch,tmp_path,fail_first):
    from experiments.model_policy import run_pair, report
    monkeypatch.setattr(run_pair,'verify_frozen',lambda out:{'order':['full','adaptive'],'model_snapshot':{'path':'/fake/model'}})
    monkeypatch.setattr(run_pair,'model_processes',lambda:[])
    monkeypatch.setattr(run_pair,'wait_server',lambda *a:None)
    monkeypatch.setattr(run_pair,'free_port',lambda:9999)
    monkeypatch.setattr(run_pair,'find_window',lambda *a:77)
    monkeypatch.setattr(run_pair.time,'sleep',lambda *a:None)
    monkeypatch.setattr(report,'generate',lambda root:None)
    commands=[];stopped=[]
    class Proc:
        def __init__(self,command,**kwargs):
            assert kwargs['start_new_session']
            self.command=command;self.returncode=0
            commands.append(command)
            if '--out' in command:
                arm=Path(command[command.index('--out')+1]);arm.mkdir()
                self.returncode=2 if fail_first else 0
                atomic_json(arm/'guard.json',{'complete':not fail_first,'stop':'test guard' if fail_first else None})
        def poll(self):return self.returncode
    monkeypatch.setattr(run_pair.subprocess,'Popen',Proc)
    monkeypatch.setattr(run_pair,'stop_group',lambda proc,**kw:stopped.append(proc))
    if fail_first:
        with pytest.raises(RuntimeError,match='stopped'):run_pair.execute(tmp_path)
    else:run_pair.execute(tmp_path)
    supervisors=[c for c in commands if '--out' in c]
    assert len(supervisors)==(1 if fail_first else 2)
    assert [c[c.index('--mode')+1] for c in supervisors]==(['full'] if fail_first else ['full','adaptive'])
    assert all('--model-path' in c and c[c.index('--duration')+1]=='300' for c in supervisors)
    assert not any('load_worker' in str(c) for c in commands)
    assert len(stopped)==len(commands)
    assert json.loads((tmp_path/'execution.json').read_text())['complete'] is (not fail_first)
