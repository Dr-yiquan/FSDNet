import torch
import torch.nn as nn
import torch.nn.functional as F



class UpsampleLayer(nn.Module):
    def __init__(self, mode: str = "bilinear", align_corners: bool = False):
        super().__init__()
        self.mode = mode
        self.align_corners = align_corners

    def forward(self, x, size):
        # 这里现在用普通插值，后面你可以改成 DySample 等动态上采样
        return F.interpolate(x, size=size, mode=self.mode, align_corners=self.align_corners)



class MultiScaleEncoderBlock(nn.Module):
    """
    in_c -> mid_c
    - 先做一次 1x1 + DW 3x3 基础卷积
    - 然后在基础特征上做 2/4/8 倍池化，再上采样回原尺寸
    - 最后用“求和”融合多尺度响应（也可以改成 concat+1x1）
    """
    def __init__(self,
                 in_c: int,
                 mid_c: int,
                 use_pool2: bool = True,
                 use_pool4: bool = True,
                 use_pool8: bool = False,
                 fuse_mode: str = "sum"):
        super().__init__()
        self.use_pool2 = use_pool2
        self.use_pool4 = use_pool4
        self.use_pool8 = use_pool8
        self.fuse_mode = fuse_mode

        # 基础卷积
        self.base_conv = nn.Sequential(
            nn.Conv2d(in_c, mid_c, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_c, mid_c, kernel_size=3, stride=1,
                      padding=1, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU(inplace=True),
        )

        # 用同一个上采样封装（内部目前是 F.interpolate）
        self.upsample = UpsampleLayer(mode="bilinear", align_corners=False)

        # 如果使用 concat 融合，需要额外 1x1 做通道压缩
        in_fuse_c = mid_c
        if self.use_pool2:
            in_fuse_c += mid_c
        if self.use_pool4:
            in_fuse_c += mid_c
        if self.use_pool8:
            in_fuse_c += mid_c

        if self.fuse_mode == "conv":
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(in_fuse_c, mid_c, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(mid_c),
                nn.ReLU(inplace=True),
            )

    def forward(self, x):
        base = self.base_conv(x)   # [B, mid_c, H, W]
        B, C, H, W = base.shape

        feats = [base]

        # 多尺度池化分支
        if self.use_pool2 and H >= 2 and W >= 2:
            p2 = F.max_pool2d(base, kernel_size=2, stride=2)
            p2 = self.upsample(p2, size=(H, W))
            feats.append(p2)

        if self.use_pool4 and H >= 4 and W >= 4:
            p4 = F.max_pool2d(base, kernel_size=4, stride=4)
            p4 = self.upsample(p4, size=(H, W))
            feats.append(p4)

        if self.use_pool8 and H >= 8 and W >= 8:
            p8 = F.max_pool2d(base, kernel_size=8, stride=8)
            p8 = self.upsample(p8, size=(H, W))
            feats.append(p8)

        if self.fuse_mode == "sum":
            out = torch.stack(feats, dim=0).sum(dim=0)
        else:
            out = torch.cat(feats, dim=1)
            out = self.fuse_conv(out)

        return out   # [B, mid_c, H, W]


class FeatureFusionModule(nn.Module):
    def __init__(self, fuse_d, id_d, out_d):
        super(FeatureFusionModule, self).__init__()
        self.fuse_d = fuse_d
        self.id_d = id_d
        self.out_d = out_d

        bottleneck = max(out_d, fuse_d // 4)
        bottleneck = min(bottleneck, fuse_d)

        self.conv_fuse = nn.Sequential(
            nn.Conv2d(self.fuse_d, bottleneck, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(bottleneck),
            nn.ReLU(inplace=True),

            nn.Conv2d(bottleneck, bottleneck, kernel_size=3, stride=1,
                      padding=1, groups=bottleneck, bias=False),
            nn.BatchNorm2d(bottleneck),
            nn.ReLU(inplace=True),

            nn.Conv2d(bottleneck, self.out_d, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(self.out_d),
        )

        self.conv_identity = nn.Conv2d(self.id_d, self.out_d, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, c_fuse, c):
        c_fuse = self.conv_fuse(c_fuse)

        if c.shape[2:] != c_fuse.shape[2:]:
            c = F.interpolate(c, size=c_fuse.shape[2:], mode='bilinear', align_corners=False)

        c_out = self.relu(c_fuse + self.conv_identity(c))
        return c_out



class MultiScaleEnhancement(nn.Module):
    def __init__(self, in_d, out_d=None):
        super(MultiScaleEnhancement, self).__init__()
        if in_d is None:
            in_d = [48, 96, 192, 384, 768]
        if out_d is None:
            out_d = [48, 96, 192, 384, 768]

        self.in_d = in_d
        self.out_d = out_d

        self.mid_d = [64, 96, 128, 160, 192]

        self.encoders = nn.ModuleList([
            MultiScaleEncoderBlock(
                in_c=self.in_d[i],
                mid_c=self.mid_d[i],
                use_pool2=True,
                use_pool4=True,
                use_pool8=(i >= 2),
                fuse_mode="sum"
            )
            for i in range(5)
        ])

        # 统一上采样封装：用于跨尺度对齐（这里也先用 bilinear）
        self.upsample = UpsampleLayer(mode="bilinear", align_corners=False)

        self.fuse_d = sum(self.mid_d)

        self.conv_aggregation_s1 = FeatureFusionModule(self.fuse_d, self.in_d[0], self.out_d[0])
        self.conv_aggregation_s2 = FeatureFusionModule(self.fuse_d, self.in_d[1], self.out_d[1])
        self.conv_aggregation_s3 = FeatureFusionModule(self.fuse_d, self.in_d[2], self.out_d[2])
        self.conv_aggregation_s4 = FeatureFusionModule(self.fuse_d, self.in_d[3], self.out_d[3])
        self.conv_aggregation_s5 = FeatureFusionModule(self.fuse_d, self.in_d[4], self.out_d[4])

    def forward(self, c1, c2, c3, c4, c5):
        feats = [c1, c2, c3, c4, c5]
        conv_aggs = [
            self.conv_aggregation_s1,
            self.conv_aggregation_s2,
            self.conv_aggregation_s3,
            self.conv_aggregation_s4,
            self.conv_aggregation_s5,
        ]

        encoded_feats = [
            encoder(f) for encoder, f in zip(self.encoders, feats)
        ]

        outputs = []
        for i in range(5):
            target_h, target_w = feats[i].shape[2], feats[i].shape[3]
            aligned_feats = []

            for j in range(5):
                f = encoded_feats[j]
                if f.shape[2] != target_h or f.shape[3] != target_w:
                    f = self.upsample(f, size=(target_h, target_w))
                aligned_feats.append(f)

            fused = torch.cat(aligned_feats, dim=1)
            out_i = conv_aggs[i](fused, feats[i])
            outputs.append(out_i)

        s1, s2, s3, s4, s5 = outputs
        return s1, s2, s3, s4, s5
