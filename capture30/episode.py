import sys,os,time,json,random
from pathlib import Path
root=Path(__file__).resolve().parent
group=os.environ['GROUP']
assert group in ('clean','randomized')
base=root.parents[1]
if group=='randomized':base=base/'random40'
os.chdir(base)
sys.path[:0]=[str(base),str(root.parent),str(root.parents[2]/'RoboTwin')]
import numpy as np,yaml
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from envs.open_microwave import open_microwave
from mapping import fk,bounds,tool

seed=int(os.environ['SEED'])

bias=float(os.getenv('EXPERT_BIAS','.120'))
random.seed(seed)
out=root/'pending'/f'{group}-{seed}'
out.mkdir(parents=True,exist_ok=True)
cfg=yaml.safe_load(Path(f'env_cfg/task_config/demo_{group}.yml').read_text())
stride=30
folder='./assets/embodiments/piper-x/'
robot=yaml.safe_load(Path(folder,'config.yml').read_text())
robot.update(gripper_bias=bias,planner='mplib_screw')
cfg.update(task_name='open_microwave',embodiment=['piper-x'],dual_arm_embodied=True,eval_mode=True,save_data=False,collect_data=False,eval_video_log=False,need_plan=True,save_freq=None,
 left_robot_file=folder,right_robot_file=folder,left_embodiment_config=robot,right_embodiment_config=robot)
cfg['camera']['collect_wrist_camera']=True
import sapien
class CaptureTask(open_microwave):
 def setup_scene(self,**kwargs):
  super().setup_scene(**kwargs)
  sapien.render.set_camera_shader_dir("default")
env=CaptureTask()
env.setup_demo(now_ep_num=0,seed=seed,is_test=True,**cfg)
rob=env.robot
sys.path.append(str(root.parent/'collection_wrist'))
from wrist import diagnostic
diagnostic(env,rob)
for cam in [env.cameras.left_camera,env.cameras.right_camera]:
 assert abs(cam.get_near()-.02)<1.e-5 and abs(np.degrees(cam.fovy)-82)<.001
dt=env.scene.get_timestep()
mount=rob.left_entity.find_link_by_name('fl_base_link').get_pose().to_transformation_matrix()
B=mount[:3,:3]
def arm():
 return np.asarray(rob.left_entity.get_qpos())[[rob.left_active_joints.index(j) for j in rob.left_arm_joints]].astype(float)
def angle():return float(env.microwave.get_qpos()[0])
def solve(pose,start):
 p=B.T@(np.asarray(pose[:3])-mount[:3,3])
 m=B.T@Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
 def fun(q):
  x,r=fk(q)
  return np.r_[x-p,.14*(r@tool-m).ravel(),.0002*(q-start)]
 res=least_squares(fun,np.clip(start,*bounds),bounds=bounds,gtol=1e-7,max_nfev=60)
 return res.x,np.linalg.norm(res.fun[:3]),np.linalg.norm(res.fun[3:12])/.14
def path(now,pose,constraint_pose=None,**kw):
 q=arm()
 points=[q]
 goal=np.r_[pose.p,pose.q]
 if constraint_pose is not None:
  x,r=fk(q)
  start=B@x+mount[:3,3]
  for f in [.25,.5,.75]:
   v,e,a=solve(np.r_[start*(1-f)+goal[:3]*f,goal[3:]],points[-1])
   if e>.003 or a>.04:return dict(status='Fail')
   points.append(v)
 v,e,a=solve(goal,points[-1])
 if e>.003 or a>.04:
  print('IK fail',goal.round(3),e,a)
  return dict(status='Fail')
 points.append(v)
 if np.max(abs(q-v))<.0001:return dict(status='Success',position=np.array([v]),velocity=np.zeros((1,6)))
 _,pos,vel,_,_=rob.left_mplib_planner.TOPP(np.array(points),dt,verbose=False)
 if not len(pos) or (pos<bounds[0]-.0001).any() or (pos>bounds[1]+.0001).any():return dict(status='Fail')
 return dict(status='Success',position=pos,velocity=vel)
def batch(now,poses,**kw):
 results=[path(now,p) for p in poses]
 print('candidates',[len(r.get('position',[])) for r in results])
 return dict(status=[r['status'] for r in results],position=[r.get('position',[]) for r in results])
rob.left_planner.plan_path=path
rob.left_planner.plan_batch=batch
print(out,'stride',stride,'dt',dt,'bias',bias,'arm',arm(),env.get_arm_pose('left'))
# Select only the vertical bar collision mesh, excluding mounts, door and body.
link=env.microwave.actor.get_active_joints()[0].child_link
bars=[]
for shape in link.get_collision_shapes():
    T=(link.entity_pose*shape.local_pose).to_transformation_matrix()
    size=np.ptp(shape.vertices*shape.scale@T[:3,:3].T,axis=0)
    if size[2]>.08 and max(size[:2])<.016:bars.append(shape)
assert len(bars)==1
def contacts():
    hits=np.zeros(2)
    for c in env.scene.get_contacts():
        if bars[0] not in c.shapes:continue
        for v in c.bodies:
            if v.entity.name in ('fl_gripper_link1','fl_gripper_link2') and any(np.linalg.norm(p.impulse)>1e-7 for p in c.points):
                hits[int(v.entity.name[-1])-1]+=sum(np.linalg.norm(p.impulse) for p in c.points)/dt
    return hits
assert abs(dt-.004)<1e-7
def command():
    return np.array(rob.get_left_arm_jointState()+rob.get_right_arm_jointState())
trace=[]
record=True
if record:
    from video import Recorder
    recorder=Recorder(env,out)
tick=0
clock_start=None
paced=os.getenv("PACE","1")=="1"
def advance(goal):
    global tick,clock_start
    if clock_start is None:clock_start=time.perf_counter()
    if record:recorder.add(len(trace))
    start=command()
    tick+=1
    n=round(tick*250/30)-len(trace)
    vel=(goal-start)/(n*dt)
    for j in range(1,n+1):
        q=start+(goal-start)*j/n
        for k,side in [(0,'left'),(7,'right')]:
            rob.set_arm_joints(q[k:k+6],vel[k:k+6],side)
            rob.set_gripper(q[k+6],side,0)
        env.scene.step()
        hits=contacts()
        trace.append([angle(),np.count_nonzero(hits),*hits])
    if paced:
        remaining=clock_start+tick/30-time.perf_counter()
        if remaining>0:time.sleep(remaining)
def segment(seq,*args,**kwargs):
    a,g=seq['left_arm'],seq['left_gripper']
    n=len(a['position']) if a is not None else g['num_step']
    ticks=max(1,round(n*dt*30))
    for i in range(1,ticks+1):
        j=round(i*n/ticks)-1
        q=command()
        if a is not None:q[:6]=a['position'][j]
        if g is not None:q[6]=g['result'][j]
        advance(q)
env.take_dense_action=segment
from envs.open_microwave import ArmTag
left=ArmTag('left')

def expert():
    env.move(env.open_gripper(arm_tag=left,pos=.24))
    plan=env.grasp_actor(env.microwave,arm_tag=left,pre_grasp_dis=.08,grasp_dis=-.005,contact_point_id=0)
    if not env.plan_success:return None
    offset=[[-1.5,-7,-20],[-5,-14,6]][env.model_id]
    if os.getenv("OFFSET"):offset=np.fromstring(os.environ["OFFSET"],sep=",")
    for act in plan[1][:2]:
        act.target_pose[:3]=np.array(act.target_pose[:3])+np.asarray(offset)*.001
        if env.model_id==0:
            rot=Rotation.from_euler("xyz",np.fromstring(os.getenv("ROT","0,0,1"),sep=","),degrees=True)
            act.target_pose[3:]=np.roll((rot*Rotation.from_quat(np.roll(act.target_pose[3:],-1))).as_quat(),1)
    env.move(plan)
    if not env.plan_success:return None
    for _ in range(9):
        if all(v[1]==2 for v in trace[-25:]):break
        advance(command())
    else:return None
    begin=plan[1][1].target_pose
    idx=len(trace)
    progress=0
    begin=np.array(begin)
    reference=begin.copy()
    trim=0.
    duration=int(os.getenv("PULL_TICKS","120"))
    while progress<duration and len(trace)-idx<duration*9+150:
        q=command()
        q[6]=0.
        progress+=1
        t=progress/duration
        theta=np.deg2rad(62)*(3*t*t-2*t*t*t)
        if env.model_id==0:
            load=np.mean(np.array(trace[-16:])[:,2:4],axis=0)
            err=(load[0]-load[1])/max(1,load.sum())
            trim=np.clip(trim+np.clip(float(os.getenv("GAIN",".35"))*err,-.12,.12),-1.8,4.)
            begin[0]=reference[0]+trim*.001
        pose=rob._trans_from_gripper_to_endlink(env.door_arc_pose(begin,theta),arm_tag=left)
        target,e,r=solve(np.r_[pose.p,pose.q],q[:6])
        if e>.003 or r>.04 or np.max(abs(target-q[:6]))>.08:break
        q[:6]=target
        advance(q)
        if any(v[1]!=2 for v in trace[idx:]):break
    a=np.array(trace)[idx:]
    print("forces",np.round([x[:,2:].mean(0) for x in np.array_split(a,6)],2).tolist(),"drops",(a[:,2:]==0).sum(0))
    print("loss angles",np.degrees([v[0] for v in trace[idx:] if v[1]!=2])[:10])
    return idx

try:
    idx=expert()
    dual=np.array([v[1]==2 for v in trace[idx:]]) if idx is not None else np.array([False])
    if record:
        recorder.add(len(trace))
        recorder.finish()
    success=bool(idx is not None and len(dual)>=1000 and dual.all() and env.check_success())
    result=dict(seed=seed,group=group,model=int(env.model_id),hz=30,ticks=tick,physics=len(trace),
                pull=idx,dual=float(dual.mean()),final=float(np.degrees(angle())),success=success)
    result.update(paced=paced,elapsed=time.perf_counter()-clock_start if tick else 0)
    print('RESULT',json.dumps(result))
    if record:
        result['frames']=recorder.frames
        assert recorder.frames==tick+1
        np.save(out/'trace.npy',np.array(trace))
    if success:
        recorder.save(result,np.array(trace))
    (out/'metrics.json').write_text(json.dumps(result))
finally:
    env.close_env()
