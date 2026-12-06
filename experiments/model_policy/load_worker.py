"""Fixed-demand foreground proxy; identical scheduled jobs in every policy arm."""
import argparse, hashlib, json, time


def phase(t):
    return 'quiet' if t < 40 else 'cpu' if t < 75 else 'gpu' if t < 110 else 'mixed' if t < 145 else 'recovery'


def main():
    p=argparse.ArgumentParser();p.add_argument('--start',type=float,required=True);p.add_argument('--duration',type=float,default=180);a=p.parse_args()
    import mlx.core as mx
    mx.set_cache_limit(32<<20)
    x=mx.ones((2048,2048),dtype=mx.float16); y=mx.ones_like(x); mx.eval(x,y)
    payload=b'x'*(1<<20)
    for frame in range(int(a.duration*30)):
        target=a.start+frame/30
        delay=target-time.monotonic()
        if delay>0:time.sleep(delay)
        begin=time.monotonic(); t=frame/30; label=phase(t)
        for _ in range(12 if label in {'cpu','mixed'} else 1):hashlib.sha256(payload).digest()
        if label in {'gpu','mixed'}:
            for _ in range(2):mx.eval(x@y)
        end=time.monotonic()
        print(json.dumps(dict(frame=frame,scheduled_s=t,phase=label,service_ms=(end-begin)*1000,
                              lateness_ms=max(0,begin-target)*1000,completion_s=end-a.start)),flush=True)
if __name__=='__main__':main()
