"""Three full views with separate queries and a shared LiLa adapter."""
from copy import deepcopy
import torch
from torch import nn
from models.model_runner import VLAWrapper

CAMS=('head_camera','left_camera','right_camera')

class Cached(list):
    def __init__(self,features,tokens):
        super().__init__(features)
        self.tokens=tokens

class Concat(nn.Module):
    def __init__(self,original):
        super().__init__()
        self.original=original
    def forward(self,x):
        return x if isinstance(x,Cached) else self.original(x)

class LocalGlobal(nn.Module):
    def __init__(self,base):
        super().__init__()
        self.input_norm=base.input_norm
        self.feature_proj=base.feature_proj
        self.transformer_decoder=base.transformer_decoder
        q=base.query_embed.detach()
        assert q.shape==(1,64,768)
        self.local_queries=nn.Parameter(q.repeat(3,1,1))
        self.camera=nn.Parameter(torch.randn(3,1,768)*.02)
        self.global_queries=nn.Parameter(q[:,:32].clone())
        self.global_decoder=deepcopy(base.transformer_decoder.layers[-1])
        self.global_norm=nn.LayerNorm(768)

    def forward(self,x):
        if isinstance(x,Cached):
            return x.tokens
        b,n,d=x.shape
        assert n==915
        memory=self.feature_proj(self.input_norm(x)).reshape(b*3,305,-1)
        query=(self.local_queries+self.camera).repeat(b,1,1)
        local=self.transformer_decoder(query,memory).reshape(b,3,64,-1)
        local=(local+self.camera).flatten(1,2)
        joint=self.global_decoder(self.global_queries.expand(b,-1,-1),self.global_norm(local))
        return torch.cat([local,joint],1)

def attach(a):
    a.concat_fusion=Concat(a.concat_fusion)
    a.dino_adapters[0]=LocalGlobal(a.dino_adapters[0])
    head=a.future_feat_decoder
    q=head.query_embed.detach()
    assert q.shape==(1,300,768)
    # Each view has its own trainable patch queries. Preserve the head exactly.
    offsets=torch.randn(3,1,768)*.02
    offsets[0].zero_()
    head.query_embed=nn.Parameter((q+offsets).reshape(1,900,768))
    head.num_queries=900

class ThreeView(VLAWrapper):
    @staticmethod
    def flatten_views(x):
        assert x.ndim==5 and tuple(x.shape[1:])==(3,3,240,320)
        return x.flatten(0,1)

    def get_vision_features(self,x):
        features=super().get_vision_features(self.flatten_views(x))
        return [v.reshape(len(x),915,1024) for v in features]

    def get_future_target_features(self,x):
        z=super().get_future_target_features(self.flatten_views(x))
        return z.reshape(len(x),900,1024)

    def prepare(self,features):
        assert not self.action_model.training
        a=self.action_model
        return Cached(features,a.dino_adapters[0](a.concat_fusion(features)))
