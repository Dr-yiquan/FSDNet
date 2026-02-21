
import re
import time
import math
import numpy as np
from functools import partial
from typing import Optional, Union, Type, List, Tuple, Callable, Dict
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import rearrange, repeat
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
DropPath.__repr__ = lambda self: f"timm.DropPath({self.drop_prob})"
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager
from monai.networks.blocks.dynunet_block import UnetOutBlock
from monai.networks.blocks.unetr_block import UnetrBasicBlock, UnetrUpBlock
from rscd.models.modules.MSE import MultiScaleEnhancement



class FSDNet_encoder(nn.Module):
    """
    SwinUMamba 变化检测双时像编码器
    - 去掉解码部分
    - 双时像特征提取
    - 输出五对多尺度特征
    """
    def __init__(
        self,
        in_ch=3,
        feat_size=[48, 96, 192, 384, 768],
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        hidden_size: int = 768,
        norm_name="instance",
        res_block: bool = True,
        spatial_dims=2,
        **kwargs  
    ):
        super().__init__()
        self.feat_size = feat_size
        self.hidden_size = hidden_size


        self.mse = MultiScaleEnhancement(self.feat_size, self.feat_size)

        self.tfm = TemporalFusionModule(self.feat_size, self.feat_size)


        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, feat_size[0], kernel_size=7, stride=2, padding=3),
            nn.InstanceNorm2d(feat_size[0], eps=1e-5, affine=True),
        )


        self.vssm_encoder = VSSMEncoder(patch_size=2, in_ch=feat_size[0])

  
        self.encoder1 = UnetrBasicBlock(spatial_dims, in_ch, feat_size[0], 3, 1, norm_name, res_block)
        self.encoder2 = UnetrBasicBlock(spatial_dims, feat_size[0], feat_size[1], 3, 1, norm_name, res_block)
        self.encoder3 = UnetrBasicBlock(spatial_dims, feat_size[1], feat_size[2], 3, 1, norm_name, res_block)
        self.encoder4 = UnetrBasicBlock(spatial_dims, feat_size[2], feat_size[3], 3, 1, norm_name, res_block)
        self.encoder5 = UnetrBasicBlock(spatial_dims, feat_size[3], feat_size[4], 3, 1, norm_name, res_block)


    def extract_features(self, x):

        x1 = self.stem(x)  # stem 输出
        vss_outs = self.vssm_encoder(x1)  # VSSM 多尺度输出

        f1 = self.encoder1(x)                # 原图卷积增强
        f2 = self.encoder2(vss_outs[0])      # 尺度 1
        f3 = self.encoder3(vss_outs[1])      # 尺度 2
        f4 = self.encoder4(vss_outs[2])      # 尺度 3
        f5 = self.encoder5(vss_outs[3])      # 尺度 4
        
        return [f1, f2, f3, f4, f5]

    def forward(self, x1, x2):

        feats_t1 = self.extract_features(x1)
        feats_t2 = self.extract_features(x2)
        f1_1, f1_2, f1_3, f1_4, f1_5 = feats_t1
        f2_1, f2_2, f2_3, f2_4, f2_5 = feats_t2
        f1_1, f1_2, f1_3, f1_4, f1_5 = self.mse(*feats_t1)
        f2_1, f2_2, f2_3, f2_4, f2_5 = self.mse(*feats_t2)

        c1, c2, c3, c4, c5 = self.tfm(f1_1, f1_2, f1_3, f1_4, f1_5,
                                      f2_1, f2_2, f2_3, f2_4, f2_5)


        return [c1, c2, c3, c4, c5]

    


