import math
import torch.nn as nn
import torch
import torch.nn.functional as F
import numpy as np
from einops import rearrange
import cv2


from torch.nn import init
import numbers
import torch.fft as fft
from torchvision.transforms import Resize, functional
'''
初始版本解码器，只把上采样封装成psample_block

'''


def upsample_block(up_layer, conv_layer, x_high, x_low):
    """
    解码阶段的一个上采样块：上采样 + 拼接 + 卷积
    
    参数:
        up_layer: 上采样层 (ConvTranspose2d)
        conv_layer: 特征融合卷积层 (DoubleConv)
        x_high: 高层特征 (decoder 输出)
        x_low: 编码器跳跃连接特征

    返回:
        上采样 + 拼接 + 卷积处理后的特征图
    """
    x_up = up_layer(x_high)                      # 上采样
    x_cat = torch.cat((x_low, x_up), dim=1)      # 拼接
    out = conv_layer(x_cat)                      # 卷积融合
    return out
class FSDNet_decoder(nn.Module):
    def __init__(self, mid_d=512, out_ch=1, ratio=1):
        super(FSDNet_decoder, self).__init__()
        self.mid_d = mid_d
        self.out_ch = out_ch

        self.fsd4 = FSD(low_c=384, high_c=768, gca_c=512, freq_c=512)
        self.fsd3 = FSD(low_c=192, high_c=384, gca_c=512, freq_c=512)
        self.fsd2 = FSD(low_c=96,  high_c=192, gca_c=512, freq_c=512)
        self.fsd1 = FSD(low_c=48,  high_c=96,  gca_c=512, freq_c=512)

        self.fgdm4 = FGDM(low_in=384, high_in=768, gc_in=512, out_ch=384, style='lp')
        self.fgdm3 = FGDM(low_in=192, high_in=384, gc_in=512, out_ch=192, style='lp')
        self.fgdm2 = FGDM(low_in=96,  high_in=192, gc_in=512, out_ch=96,  style='pl')
        self.fgdm1 = FGDM(low_in=48,  high_in=96,  gc_in=512, out_ch=48,  style='pl')

        self.gca4 = FACU(
            in_d1=384,
            in_d2=768,
            out_d=512,
            iter_steps=8,
            use_wavelet=True,
            idwt_learnable=False
        )

        self.cls = nn.Conv2d(48, self.out_ch, kernel_size=1)

    def forward(self, x):
        c1, c2, c3, c4, c5 = x

        gc_c4, LL4, HF4 = self.gca4(c4, c5)

        p4 = self.fsd4(c4, c5, LL4, HF4)
        p4, _ = self.fgdm4(p4, c5, gc_c4)

        p3 = self.fsd3(c3, p4, LL4, HF4)
        p3, _ = self.fgdm3(p3, p4, gc_c4)


        p2 = self.fsd2(c2, p3, LL4, HF4)
        p2, _ = self.fgdm2(p2, p3, gc_c4)


        p1 = self.fsd1(c1, p2, LL4, HF4)
        p1, _ = self.fgdm1(p1, p2, gc_c4)


        out = torch.sigmoid(self.cls(p1))
        return out
