"""Read-only checks on accepted synchronized trajectories. No model or optimizer."""
import json,sys,time,collections,os
from pathlib import Path
import numpy as np,h5py,cv2
os.chdir(Path(__file__).resolve().parent)
cv2.setNumThreads(1)
def validate(d):
    r=json.loads((d/'metrics.json').read_text())
    assert r['success'] and r['final']>=54 and r['dual']==1 and r['drops']==0
    n=r['frames']
    assert n==r['ticks']+1
    path=Path('dataset/open_microwave')/('demo_'+r['group'])/'data'/f"episode{r['seed']:04}.hdf5"
    assert path.resolve()==(d/'episode.hdf5').resolve()
    with h5py.File(path,'r') as f:
        assert f.attrs['seed']==r['seed'] and f.attrs['split']==r['group'] and f.attrs['hz']==30
        trace=f['contact/trace'][:]
        assert np.array_equal(trace,np.load(d/'trace.npy'))
        assert len(trace)==r['physics'] and r['physics']-r['pull']==1000
        assert (trace[-1025:,1]==2).all() and (trace[-1025:,2:]>0).all()
        t=f['physics_step'][:]
        assert np.array_equal(t,np.rint(np.arange(n)*250/30)) and t[-121]==r['pull']
        assert np.allclose(f['seconds'][:],t/250)
        angle=np.degrees(f['door_rad'][:])
        assert abs(angle[-1]-r['final'])<1e-4 and abs(angle[-121])<5
        actions=f['joint_action/vector'][:]
        assert actions.shape==(n,14) and np.isfinite(actions).all()
        for side,k in [('left',6),('right',13)]:
            assert np.allclose(f['endpose/'+side+'_gripper'][:],actions[:,k])
            assert f['endpose/'+side+'_endpose'].shape==(n,7)
        assert abs(actions[-120:,6]).max()<1e-6
        assert set(f['observation'].keys())=={'head_camera','left_camera','right_camera'}
        for cam in f['observation']:
            buf=f['observation/'+cam+'/rgb']
            assert len(buf)==n
            for i in (0,n-121,n-105,n-1):
                im=cv2.imdecode(np.frombuffer(buf[i],dtype=np.uint8),1)
                assert im.shape==(240,320,3)
    cap=cv2.VideoCapture(str(d/'replay.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    assert cap.get(cv2.CAP_PROP_FPS)==30 and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n
    cap.set(cv2.CAP_PROP_POS_FRAMES,n-1)
    assert cap.read()[0]
    cap.release()
    return dict(group=r['group'],seed=r['seed'],model=r['model'],frames=n,angle=r['final'],steps=1000,
                min_load=float(trace[-1000:,2:].min()),clutter=r['clutter'],path=str(path))
def run(final):
    status=json.loads(Path('status.json').read_text())
    data=[]
    for item in status['clips']:
        key=item['group']+'-'+str(item['seed'])
        try:data.append(validate(Path('done')/key))
        except Exception:
            print('INVALID',key,flush=True)
            raise
    assert len(data)==len({(r['group'],r['seed']) for r in data})
    groups={}
    for g,n in status['targets'].items():
        rows=[r for r in data if r['group']==g]
        if final:assert len(rows)==n
        if rows:groups[g]=dict(count=len(rows),models=dict(collections.Counter(r['model'] for r in rows)),
            angle_min=min(r['angle'] for r in rows),angle_mean=np.mean([r['angle'] for r in rows]),
            frames=sum(r['frames'] for r in rows),with_clutter=sum(r['clutter']>0 for r in rows))
        old=Path('../longrun/dataset/open_microwave')/('demo_'+g)/'data'
        assert len([p for p in old.glob('*.hdf5') if p.is_file()])==50
    if final:
        assert status['phase']=='complete' and not list(Path('pending').iterdir())
        assert len(list(Path('done').iterdir()))==len(data)==sum(status["targets"].values())
    report=dict(verified=len(data),groups=groups,pull_steps=len(data)*1000,drops=0,
                rejected=dict(collections.Counter(r['reason'] for r in status['rejected'])))
    print(json.dumps(report),flush=True)
    if final:
        Path('audit.json').write_text(json.dumps(report,indent=2))
        Path('manifest.json').write_text(json.dumps(data,indent=2))
if __name__=='__main__':run('--final' in sys.argv)
