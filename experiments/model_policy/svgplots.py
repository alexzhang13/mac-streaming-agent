"""Dependency-free, offline SVG time-series panels for the experiment report."""
from html import escape
import math

COLORS = ['#2563eb','#d97706','#16a34a','#9333ea','#dc2626','#0891b2']

def finite(value):
    return isinstance(value,(int,float)) and math.isfinite(value)


def panels(path, title, charts, *, columns=2, duration=300, markers=()):
    width=1320; card_w=width/columns; card_h=250
    height=66+math.ceil(len(charts)/columns)*card_h
    out=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title,quote=True)}">',
         '<style>text{font-family:system-ui,sans-serif;fill:#263445} .tick{font-size:11px;fill:#53657b}.title{font-size:15px;font-weight:600}</style>',
         f'<rect width="{width}" height="{height}" fill="#f6f8fc"/><text x="24" y="32" font-size="19" font-weight="600">{escape(title)}</text>']
    for index,chart in enumerate(charts):
        ox=(index%columns)*card_w;oy=54+(index//columns)*card_h
        x0=ox+chart.get('left',66);y0=oy+67;w=card_w-chart.get('left',66)-25;h=145
        series=chart.get('series',[])
        values=[v for s in series for t,v in s['points'] if finite(t) and finite(v) and 0<=t<=duration]
        low,high=chart.get('bounds',(min([0,*values]),max([1,*values])))
        if high<=low:high=low+1
        if 'bounds' not in chart:high+=.08*(high-low)
        def x(t):return x0+max(0,min(duration,t))/duration*w
        def y(v):return y0+h-(v-low)/(high-low)*h
        out.append(f'<text class="title" x="{ox+18}" y="{oy+19}">{escape(chart["title"])}</text>')
        for si,s in enumerate(series):
            color=s.get('color',COLORS[si%len(COLORS)])
            lx=ox+18+(si%2)*(card_w/2);ly=oy+37+(si//2)*14
            out.append(f'<path d="M{lx} {ly-3}h13" stroke="{color}" stroke-width="2" stroke-dasharray="{"4 3" if s.get("dash") else "none"}"/><text class="tick" x="{lx+18}" y="{ly}">{escape(s["label"])}</text>')
        ticks=chart.get('ticks',[(low,f'{low:.1f}'),((low+high)/2,f'{(low+high)/2:.1f}'),(high,f'{high:.1f}')])
        for v,label in ticks:
            out.append(f'<path d="M{x0} {y(v):.2f}h{w}" stroke="#dce3ee"/><text class="tick" x="{x0-8}" y="{y(v)+4:.2f}" text-anchor="end">{escape(label)}</text>')
        for t in markers:
            out.append(f'<path d="M{x(t):.2f} {y0}v{h}" stroke="#e7ebf2"/>')
        for t in (0,duration/2,duration):
            out.append(f'<text class="tick" x="{x(t):.2f}" y="{y0+h+19}" text-anchor="middle">{t:g}s</text>')
        for si,s in enumerate(series):
            color=s.get('color',COLORS[si%len(COLORS)]);segment=[];last=None
            def flush():
                if not segment:return
                if s.get('scatter') or len(segment)==1:
                    for t,v in segment:
                        out.append(f'<circle cx="{x(t):.2f}" cy="{y(v):.2f}" r="2.5" fill="{color}"/>')
                else:
                    d=f'M{x(segment[0][0]):.2f} {y(segment[0][1]):.2f}'
                    for t,v in segment[1:]:
                        if chart.get('step'):d+=f'H{x(t):.2f}V{y(v):.2f}'
                        else:d+=f'L{x(t):.2f} {y(v):.2f}'
                    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.6" stroke-dasharray="{"4 3" if s.get("dash") else "none"}"/>')
                segment.clear()
            for t,v in s['points']:
                if not finite(t) or not finite(v) or not 0<=t<=duration:
                    flush();last=None;continue
                if last is not None and t-last>chart.get('max_gap',3):flush()
                segment.append((t,v));last=t
            flush()
        if not values:
            out.append(f'<text class="tick" x="{x0+w/2}" y="{y0+h/2}" text-anchor="middle">Unavailable / no samples</text>')
    out.append('</svg>');path.write_text(''.join(out))
