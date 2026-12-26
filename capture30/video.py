import numpy as np,cv2,sapien,subprocess,imageio_ffmpeg
from pathlib import Path
import h5py,json,time
cv2.setNumThreads(1)

class Recorder:
    def __init__(self,env,out):
        self.env=env
        self.out=out
        self.cam=env.scene.add_camera(name='grasp_detail',width=640,height=480,fovy=.69,near=.008,far=5.)
        self.initial=np.asarray(env.microwave.get_contact_point(0)[:3])
        self.center=self.initial+np.array([0.,0.,-.038 if env.model_id==0 else -.008])
        self.frames=0
        self.rgb={k:[] for k in ['head_camera','left_camera','right_camera']}
        self.state=[]
        self.cmd=[]
        self.steps=[]
        self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo',
            '-pix_fmt','rgb24','-s','1280x960','-r','30','-i','-','-c:v','libx264','-threads','3','-preset','veryfast',
            '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'replay.mp4')],stdin=subprocess.PIPE)
    def add(self,step):
        env=self.env
        theta=float(env.microwave.get_qpos()[0])
        def arc(p):return np.array(env.door_arc_pose([*p,1,0,0,0],theta)[:3])
        pos=arc(self.center+[.026,-.103,-.052])
        f=arc(self.center)-pos
        f/=np.linalg.norm(f)
        l=np.cross([0,0,1],f)
        l/=np.linalg.norm(l)
        m=np.eye(4)
        m[:3,:3]=np.stack([f,l,np.cross(f,l)],1)
        m[:3,3]=pos
        self.cam.entity.set_pose(sapien.Pose(m))
        full=env.get_obs()
        obs=full['observation']
        self.steps.append(step)
        self.cmd.append(full['joint_action']['vector'])
        self.state.append(full['endpose'])
        for cam,frames in self.rgb.items():
            img=obs[cam]['rgb']
            assert img.shape==(240,320,3) and img.dtype==np.uint8
            ok,jpeg=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            frames.append(jpeg)
        if self.frames%30==0:
            (self.out/'progress').write_text(str(self.frames))
        self.cam.take_picture()
        close=(self.cam.get_picture('Color')[:,:,:3]*255).clip(0,255).astype('uint8')
        head,left,right=[cv2.resize(obs[k+'_camera']['rgb'],(640,480)) for k in ('head','left','right')]
        canvas=np.vstack([np.hstack([close,head]),np.hstack([left,right])])
        self.proc.stdin.write(canvas.tobytes())
        self.frames+=1
        if self.frames==245:
            cv2.imwrite(str(self.out/'cover.jpg'),cv2.resize(canvas,(640,480))[:,:,::-1])
    def finish(self):
        self.proc.stdin.close()
        assert self.proc.wait()==0

    def save(self,r,trace):
        n=self.frames
        a=np.asarray(self.cmd,dtype='f')
        t=np.asarray(self.steps)
        start=r['pull']
        assert np.isfinite(trace).all() and (trace[start-25:,1]==2).all() and (trace[start-25:,2:]>0).all()
        assert len(trace)-start==1000 and t[-121]==start and t[-1]==len(trace)
        assert np.array_equal(t,np.rint(np.arange(n)*250/30).astype(int))
        assert a.shape==(n,14) and np.isfinite(a).all() and np.max(abs(a[-120:,6]))<1e-6
        assert r['final']>=54 and r['success'] and r['dual']==1
        env=self.env
        pose=env.microwave.actor.get_root_pose()
        r.update(finished=time.time(),threshold=54,version='grip30-v1',physics_hz=250,
                 clutter=len(env.record_cluttered_objects),table_bias=float(env.table_z_bias),
                 root_pose=np.r_[pose.p,pose.q].tolist(),camera_order=list(self.rgb),
                 wall=str(env.wall_texture),table=str(env.table_texture),crazy_light=bool(env.crazy_random_light),
                 pull_steps=len(trace)-start,drops=0,model_id=r['model'])
        path=self.out/'episode.hdf5'
        with h5py.File(path,'w') as f:
            f.attrs.update(task='open_microwave',seed=r['seed'],split=r['group'],robot='piper-x',hz=30,
                           scene=json.dumps(r),alignment='at t, next command is joint_action/vector[t+1]')
            f['joint_action/vector']=a
            f['physics_step']=t
            f['seconds']=t/250
            f['door_rad']=np.r_[0,trace[:,0]][t]
            f['contact/trace']=trace
            f['contact/trace'].attrs['columns']='door_rad,contact_count,finger1_N,finger2_N'
            for k in self.state[0]:
                x=np.asarray([row[k] for row in self.state],dtype='f')
                assert np.isfinite(x).all()
                if 'endpose' in k:assert x.shape==(n,7) and np.allclose(np.linalg.norm(x[:,3:],axis=1),1,atol=1e-4)
                f['endpose/'+k]=x
            for cam,frames in self.rgb.items():
                dataset=f.create_dataset('observation/'+cam+'/rgb',data=np.asarray([b.tobytes() for b in frames],dtype='S'),chunks=(1,),compression='lzf')
                dataset.attrs['codec']='jpg (cv2.imdecode returns RGB)'
        with h5py.File(path,'r') as f:
            assert np.array_equal(f['contact/trace'][:],trace)
            for cam in self.rgb:
                encoded=f['observation/'+cam+'/rgb'][:]
                assert len(encoded)==n
                for buf in encoded:
                    im=cv2.imdecode(np.frombuffer(buf,np.uint8),1)
                    assert im is not None and im.shape==(240,320,3)
        video=cv2.VideoCapture(str(self.out/'replay.mp4'),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,2])
        assert video.get(cv2.CAP_PROP_FPS)==30
        total=0
        while video.grab():total+=1
        video.release()
        assert total==n and (self.out/'cover.jpg').is_file()
        r['bytes']=sum(p.stat().st_size for p in self.out.iterdir())
