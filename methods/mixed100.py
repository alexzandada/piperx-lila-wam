from build_model import build, OmegaConf, CAMS, normalize_image_np
import os,json,time,math,fcntl,traceback
from pathlib import Path
import torch,numpy as np,h5py,cv2
from torch.utils.data import Dataset,DataLoader
root=Path(__file__).resolve().parent
os.chdir(root)
out=root/'mixed100'
out.mkdir(exist_ok=True)
lk=open(out/'lock','w')
fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (out/'latest.pt').exists()
data=root.parent/'capture30'
cv2.setNumThreads(1)
start=time.monotonic()
def elapsed():return time.monotonic()-start
class Mixed(Dataset):
    def __init__(self,cfg):
        audit=json.loads((data/'audit.json').read_text())
        assert audit['verified']==100 and audit['drops']==0
        self.rows=json.loads((data/'manifest.json').read_text())
        assert len(self.rows)==100 and sum(x['group']=='clean' for x in self.rows)==50
        self.idx=[(i,t) for i,r in enumerate(self.rows) for t in range(r['frames']-32)]
        self.cache={}
        self.task=np.load(Path(cfg.dataset.task_cond_dir)/'open_microwave/task_cond.npy').astype('f')
    def __len__(self):return len(self.idx)
    def __getitem__(self,index):
        i,t=self.idx[index]
        if i not in self.cache:
            f=h5py.File(data/self.rows[i]['path'],'r')
            q=f['endpose']
            s=np.column_stack([q[k][:] for k in ('left_endpose','left_gripper','right_endpose','right_gripper')])
            self.cache[i]=(f,s,f['joint_action/vector'][:],[f['observation/'+k+'/rgb'] for k in CAMS])
        f,s,a,cams=self.cache[i]
        def rgb(j):
            return np.stack([normalize_image_np(cv2.imdecode(np.frombuffer(c[j],np.uint8),1)) for c in cams])
        return dict(pixel_values=rgb(t),future_pixel_values=rgb(t+16),state=s[t],action_sequence=a[t+1:t+33],task_cond=self.task)
def report(**kw):
    state.update(kw,seconds=round(elapsed(),1),updated=time.time())
    tmp=out/'status.tmp'
    tmp.write_text(json.dumps(state,ensure_ascii=False))
    tmp.replace(out/'status.json')
    print(state['phase'],state.get('epoch'),state.get('step'),state.get('loss'),state['seconds'],flush=True)
state=dict(phase='starting',history=[],max_epochs=10,limit_seconds=3300)
def train():
    torch.manual_seed(42)
    cfg=OmegaConf.load('config.yaml')
    cfg.training.epochs=10
    cfg.training.grad_accum_steps=2
    cfg.dataset.dataset_dir=str(data/'dataset')
    assert cfg.dataset.future_frame_offset==16 and tuple(cfg.dataset.camera_names)==CAMS
    OmegaConf.save(cfg,out/'config.yaml')
    ds=Mixed(cfg)
    loader=DataLoader(ds,batch_size=32,shuffle=True,num_workers=4,pin_memory=True,persistent_workers=True,prefetch_factor=2)
    report(episodes=len(ds.rows),windows=len(ds),per_epoch=len(loader))
    model=build(cfg)
    net=model.action_model
    fast=[];slow=[]
    for k,p in net.named_parameters():
        (fast if any(z in k for z in ('local_queries','global_queries','global_decoder','global_norm','.camera','future_feat_decoder.query_embed')) else slow).append(p)
    opt=torch.optim.AdamW([dict(params=slow,lr=7e-6),dict(params=fast,lr=6e-5)],betas=(.9,.99),weight_decay=.01,fused=True)
    target=10
    for epoch in range(1,11):
        tic=elapsed()
        sums=np.zeros(3);seen=0
        opt.zero_grad(set_to_none=True)
        for step,batch in enumerate(loader,1):
            n=len(batch['state'])
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,info=model(batch)
            assert torch.isfinite(loss)
            size=min(64,len(ds)-((step-1)//2)*64)
            (loss*(n/size)).backward()
            if step%2==0 or step==len(loader):
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                opt.zero_grad(set_to_none=True)
            sums+=np.array([loss.item(),info['loss_mse'],info['loss_future_feat']])*n
            seen+=n
            if step in (2,10) or step%25==0 or step==len(loader):
                report(phase='training',epoch=epoch,step=step,loss=sums[0]/seen,action=sums[1]/seen,future=sums[2]/seen,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
        assert seen==len(ds)
        duration=elapsed()-tic
        state['history'].append(dict(epoch=epoch,loss=sums[0]/seen,action=sums[1]/seen,future=sums[2]/seen,seconds=duration))
        temp=out/'checkpoint.tmp'
        torch.save(dict(architecture='query224',cameras=CAMS,model_state_dict=net.state_dict(),epoch=epoch,history=state['history'],robot='piper-x',action_space='native_qpos',hz=30),temp)
        temp.replace(out/'latest.pt')
        if epoch==1:os.link(out/'latest.pt',out/'epoch1.pt')
        target=min(10,epoch+int(max(0,3300-elapsed())/(duration*1.03+4)))
        report(completed=epoch,planned_epochs=target)
        if epoch>=target:break
        for g,lr in zip(opt.param_groups,[7e-6,6e-5]):
            g['lr']=1e-6+(lr-1e-6)*.5*(1+math.cos(math.pi*epoch/target))
    report(phase='complete')
if __name__=='__main__':
    try:train()
    except Exception:
        report(phase='error',reason=traceback.format_exc()[-800:])
        raise
