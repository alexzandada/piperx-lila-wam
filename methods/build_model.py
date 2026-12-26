"""Model setup extracted from the training probe. Supply trusted LiLa weights locally."""
from pathlib import Path
import numpy as np
import torch
from train import ModelFactory, build_train_config_from_yaml, OmegaConf
from fusion import CAMS, ThreeView, attach

lila = Path('lila')

def normalize_image_np(image):
    x = image.astype(np.float32) / 255.0
    x -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    x /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return x.transpose(2, 0, 1)

def build(cfg):
    v,dim,reg,patch=ModelFactory.create_vision_encoder(cfg.model.vision_encoder.checkpoint_path,torch.bfloat16,'cuda')
    layers=list(cfg.model.vision_encoder.feat_layers)
    a=ModelFactory.create_action_model(cfg,dino_hidden_size=dim,num_dino_layers=len(layers),task_cond_dim=dim,patch_size=patch)
    state=torch.load(lila/'checkpoint.pt',map_location='cpu',weights_only=True)['model_state_dict']
    print(a.load_state_dict(state,strict=True))
    before=sum(p.numel() for p in a.parameters())
    attach(a)
    print('original/expanded',before,sum(p.numel() for p in a.parameters()))
    assert torch.equal(a.future_feat_decoder.query_embed[:,:300],state['future_feat_decoder.query_embed'])
    a.cuda().train()
    return ThreeView(vision_encoder=v.eval(),action_model=a,time_sampler=cfg.training.time_sampler,
        feat_layers=layers,include_cls_register=True,num_register_tokens=reg,device='cuda',dtype=torch.bfloat16,
        norm_stats_path='stats.json',train_config=build_train_config_from_yaml(cfg),
        future_feat_target_layer=cfg.model.future_feat.target_layer)
