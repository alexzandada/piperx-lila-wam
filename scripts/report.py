"""Rebuild the thesis tables and vector charts with standard Python 3.9+."""
import csv
import json
import math
from collections import Counter
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results'
FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
GROUPS = {'clean':'标准', 'randomized':'复杂'}


def read(key):
    with (DATA / (key+'.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def load(key):
    return json.loads((DATA / (key+'.json')).read_text())


def key(row):
    return (row.get('group', row.get('scene')), int(row['seed']))


def by_run(rows, name):
    return {key(r):r for r in rows if r['run']==name}


def figure(title, height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
            f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" rx="15" fill="#f6f8fb"/>',
            '<g font-family="Arial, sans-serif" fill="#183750">']


def label(x,y,text,size=15,color='#183750',anchor='start'):
    return f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{escape(str(text))}</text>'


def line(x,y,u,v,c='#cad6df',w=1):
    return f'<path d="M{x:.2f} {y:.2f} L{u:.2f} {v:.2f}" stroke="{c}" stroke-width="{w}"/>'


def save(items, name):
    (FIG/name).write_text('\n'.join(items+['</g></svg>','']),encoding='utf-8')


def compare():
    pairs = read('pairs')
    a,b = [by_run(pairs,n) for n in ('longrun','threecam')]
    split = load('split')
    assert [len(split[n]) for n in ('train','val','test')]==[122,20,10]
    # The original seed file is a union. Four IDs are environment-specific.
    assert len(set(sum(split.values(),[])))==152
    for excluded in ({300,301},{270,285}):
        assert len(set(split['train'])-excluded)==120
    assert len(pairs)==40 and set(a)==set(b)=={(g,s) for g in GROUPS for s in split['test']}
    svg = figure('Peak door angle by paired scene and seed',470)
    colors = ['#4564aa','#00826b']
    svg += [label(32,36,'Peak door angle (degrees)',22),label(455,35,'●  Head only',16,colors[0]),
            label(611,35,'●  Three views',16,colors[1]),label(820,35,'54° threshold',16,'#ba4a24')]
    for i,g in enumerate(GROUPS):
        x0 = 75+485*i
        svg.append(label(x0,78,['Standard','Randomized'][i],19))
        for t in (0,15,30,45,54,60):
            x=x0+t*6.6
            svg.extend([line(x,100,x,422,'#ba4a24' if t==54 else '#dce4eb'),label(x,445,t,13,anchor='middle')])
        wins = 0
        for j,s in enumerate(sorted(split['test'])):
            p,q = [m[g,s] for m in (a,b)]
            assert p['model_id']==q['model_id']
            y = 117+32*j
            x,u = [x0+float(r['peak'])*6.6 for r in (p,q)]
            wins+=int(u>x)
            svg += [label(x0-14,y+5,s,15,anchor='end'), line(x,y,u,y,'#a9b9c5',3)]
            for v,c in zip([x,u],colors):
                svg.append(f'<circle cx="{v:.2f}" cy="{y}" r="5.3" fill="{c}"/>')
        for name,m in [('head',a),('three',b)]:
            rows=[r for (scene,_),r in m.items() if scene==g]
            assert all((float(r['peak'])>=54)==(r['success']=='True') for r in rows)
            print(g,name,'mean peak %.3f'%mean(float(r['peak']) for r in rows),
                  'success',sum(r['success']=='True' for r in rows),'of',len(rows))
        print('Higher peaks with three views:',wins)
    save(svg,'paired.svg')
    return a,b


def audit():
    data,failed = read('expert'),read('rejections')
    report = load('audit')
    assert len(set(map(key,data+failed)))==len(data)+len(failed)==116
    assert Counter(r['reason'] for r in failed)==report['rejected']
    assert all(float(r['angle'])>=54 and float(r['min_load'])>0 and int(r['steps'])==1000 for r in data)
    assert sum(int(r['steps']) for r in data)==report['pull_steps']==100000
    for g in GROUPS:
        rows=[r for r in data if r['group']==g]
        stats=report['groups'][g]
        assert len(rows)==stats['count']==50
        assert sum(int(r['frames']) for r in rows)==stats['frames']
        assert Counter(r['model'] for r in rows)==stats['models']
        assert math.isclose(mean(float(r['angle']) for r in rows),stats['angle_mean'])
        print(g,'kept',len(rows),'of',sum(r['group']==g for r in data+failed))
    train=load('mixed')
    assert sum(int(r['frames'])-32 for r in data)==train['windows']==27810
    assert len(train['history'])==train['completed']
    assert train['phase']=='complete' and train['step']==train['per_epoch']==870
    assert train['completed']==5 and train['history'][-1]['loss']==train['loss']
    print('Training:',train['windows'],'windows,',train['completed'],'epochs, final loss',train['loss'])
    for r in train['history']:
        assert abs(r['loss']-r['action']-.5*r['future'])<1e-5
    for r in read('validation'):
        assert abs(float(r['total'])-float(r['action_mse'])-.5*float(r['future_feature']))<1e-5
    pilots=read('pilots')
    assert len(pilots)==140
    for i in range(1,15):
        rows=[r for r in pilots if int(r['experiment'])==i]
        assert len(rows)==10 and len(set(map(key,rows)))==10
        print(i,rows[0]['run'],sum(r['success']=='True' for r in rows),'of 10, mean peak %.2f'%mean(float(r['peak_deg']) for r in rows))
    return data


def plot_trace(data):
    tr=read('pull_example')
    assert [int(r['step']) for r in tr]==list(range(1,1001))
    row=next(r for r in data if key(r)==('randomized',11))
    assert abs(float(tr[-1]['angle_deg'])-float(row['angle']))<1e-5
    assert min(float(r[n]) for n in ['finger_1_N','finger_2_N'] for r in tr)>0
    svg=figure('Expert pull, randomized scene 11',445)
    svg.extend([label(32,35,'Expert pull   /   randomized #11',21),label(965,35,'250 Hz    ·    1,000 steps',15,anchor='end')])
    for i in range(5):
        x=80+i*218
        svg.extend([line(x,78,x,390),label(x,418,f'{i} s',15,anchor='middle')])
    for k,base,unit,fields,colors in [(70,210,'Door angle (deg)',['angle_deg'],['#183750']),
                                      (10,390,'Contact impulse magnitude / step duration (N)',['finger_1_N','finger_2_N'],['#00826b','#be5a24'])]:
        svg.append(label(80,base-142,unit,15))
        if k==10:
            k=max(10,math.ceil(max(float(r[f]) for r in tr for f in fields)))
            svg.extend([label(750,245,'Finger 1',15,colors[0]),label(854,245,'Finger 2',15,colors[1])])
        for z in (0,k/2,k):
            y=base-z*122/k
            svg.extend([line(80,y,952,y),label(64,y+5,f'{z:g}',14,anchor='end')])
        for f,c in zip(fields,colors):
            pts=' '.join(f"{80+int(r['step'])*.872:.2f},{base-122*float(r[f])/k:.2f}" for r in tr)
            svg.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="1.6"/>')
    save(svg,'pull.svg')


if __name__=='__main__':
    compare()
    plot_trace(audit())
