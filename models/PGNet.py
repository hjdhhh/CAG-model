# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
import torch
import torch.nn as nn
from sympy.tensor.array.expressions import Reshape
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from functools import partial
from typing import List
from torch import Tensor
import torch.nn.functional as F
import torchvision.models as models
import os,copy

try:
    from mmdet.models.builder import BACKBONES as det_BACKBONES
    from mmdet.utils import get_root_logger
    from mmcv.runner import _load_checkpoint

    has_mmdet = True
except ImportError:
    print("If for detection, please install mmdetection first")
    has_mmdet = False


def tri_modal_co_attention(iq, ap, fft, d_k):
    query_iq = iq
    query_ap = ap
    query_fft = fft
    key_iq = iq
    value_iq = iq

    attn_weights_iq = torch.matmul(query_iq, key_iq.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    attn_weights_ap = torch.matmul(query_ap, key_iq.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    attn_weights_fft = torch.matmul(query_fft, key_iq.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    print(attn_weights_iq.shape)

    attn_weights_iq = F.softmax(attn_weights_iq, dim=-1)
    attn_weights_ap = F.softmax(attn_weights_ap, dim=-1)
    attn_weights_fft = F.softmax(attn_weights_fft, dim=-1)
    print(attn_weights_iq.shape)

    attn_output_iq = torch.matmul(attn_weights_iq, value_iq)
    attn_output_ap = torch.matmul(attn_weights_ap, value_iq)
    attn_output_fft = torch.matmul(attn_weights_fft, value_iq)
    print(attn_output_iq.shape)

    attn_output_concat = torch.cat([attn_output_iq, attn_output_ap, attn_output_fft], dim=1)
    #print(attn_output_concat.shape)
    # 返回拼接后的输出
    return attn_output_concat

class Partial_conv3(nn.Module):

    def __init__(self, dim, n_div, forward):
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = nn.Conv2d(self.dim_conv3, self.dim_conv3, 3, 1, 1, bias=False)

        if forward == 'slicing':
            self.forward = self.forward_slicing
        elif forward == 'split_cat':
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError

    def forward_slicing(self, x: Tensor) -> Tensor:
        # only for inference
        x = x.clone()  # !!! Keep the original input intact for the residual connection later
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(x[:, :self.dim_conv3, :, :])

        return x

    def forward_split_cat(self, x: Tensor) -> Tensor:
        # for training/inference
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
        x = torch.cat((x1, x2), 1)

        return x

#########下采样层
class Downsample(nn.Module):
    """ Convolution-based downsample
    """

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, (2, 1), stride=(2, 1), ),
            nn.BatchNorm2d(out_dim),
        )

    def forward(self, x):
        x = self.conv(x)
        return x

class FFN(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop_path=0.0):
        super().__init__()
        out_features = out_features or in_features  # same as input
        hidden_features = hidden_features or in_features  # x4
        self.fc1 = nn.Sequential(
            nn.Conv2d(in_features, hidden_features, 1, stride=1, padding=0),
            nn.BatchNorm2d(hidden_features),
        )
        self.act = nn.GELU()
        self.fc2 = nn.Sequential(
            nn.Conv2d(hidden_features, out_features, 1, stride=1, padding=0),
            nn.BatchNorm2d(out_features),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        shortcut = x
        x = self.fc1(x)
        x = self.act(x)
        # x = self.fc2(x)
        x = self.drop_path(x) + shortcut
        return x


class MLPBlock(nn.Module):

    def __init__(self,
                 dim,
                 n_div,
                 mlp_ratio,
                 drop_path,
                 layer_scale_init_value,
                 act_layer,
                 norm_layer,
                 pconv_fw_type
                 ):

        super().__init__()
        self.dim = dim
        self.mlp_ratio = mlp_ratio
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.n_div = n_div

        mlp_hidden_dim = int(dim * mlp_ratio)

        mlp_layer: List[nn.Module] = [
            nn.Conv2d(dim, dim, 1, bias=False),
            norm_layer(dim),
            act_layer(),
            # nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
        ]

        self.mlp = nn.Sequential(*mlp_layer)

        self.spatial_mixing = Partial_conv3(
            dim,
            n_div,
            pconv_fw_type
        )

        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            self.forward = self.forward_layer_scale
        else:
            self.forward = self.forward

    def forward(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.spatial_mixing(x)
        x = shortcut + self.drop_path(self.mlp(x))
        return x

    def forward_layer_scale(self, x: Tensor) -> Tensor:
        shortcut = x
        x = self.spatial_mixing(x)
        x = shortcut + self.drop_path(
            self.layer_scale.unsqueeze(-1).unsqueeze(-1) * self.mlp(x))
        return x


class BasicStage(nn.Module):

    def __init__(self,
                 dim,
                 depth,
                 n_div,
                 mlp_ratio,
                 drop_path,
                 layer_scale_init_value,
                 norm_layer,
                 act_layer,
                 pconv_fw_type
                 ):
        super().__init__()

        blocks_list = [
            MLPBlock(
                dim=dim,
                n_div=n_div,
                mlp_ratio=mlp_ratio,
                drop_path=drop_path[i],
                layer_scale_init_value=layer_scale_init_value,
                norm_layer=norm_layer,
                act_layer=act_layer,
                pconv_fw_type=pconv_fw_type
            )
            for i in range(depth)
        ]

        self.blocks = nn.Sequential(*blocks_list)

    def forward(self, x: Tensor) -> Tensor:
        x = self.blocks(x)
        return x




class PatchEmbed(nn.Module):

    def __init__(self, patch_size, patch_stride, in_chans, embed_dim, norm_layer):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_stride, bias=False, padding=0)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(self.proj(x))
        return x


class PatchMerging(nn.Module):

    def __init__(self, patch_size2, patch_stride2, dim, norm_layer):
        super().__init__()
        self.reduction = nn.Conv2d(dim, 2 * dim, kernel_size=patch_size2, stride=patch_stride2, bias=False)
        if norm_layer is not None:
            self.norm = norm_layer(2 * dim)
        else:
            self.norm = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.norm(self.reduction(x))
        return x


class PGNet(nn.Module):

    def __init__(self,
                 in_chans=1,
                 num_classes=None,
                 embed_dim=96,
                 depths=(1, 2, 8, 2),
                 K=2,##标记
                 global_channels=None,##标记
                 global_blocks=None,##标记
                 mlp_ratio=2.,
                 n_div=4,
                 patch_size=(1, 4),
                 patch_stride=(1, 4),
                 patch_size2=(1, 2),  # for subsequent layers
                 patch_stride2=(1, 2),

                 patch_norm=True,
                 feature_dim=1280,
                 drop_path_rate=0.1,
                 layer_scale_init_value=0,
                 norm_layer='BN',
                 act_layer='RELU',
                 fork_feat=False,
                 init_cfg=None,
                 pretrained=None,
                 pconv_fw_type='split_cat',
                 **kwargs):
        super().__init__()

        if global_blocks is None:
            global_blocks = [2]
        if global_channels is None:
            global_channels = [256]
            #########
        if norm_layer == 'BN':
            norm_layer = nn.BatchNorm2d
        else:
            raise NotImplementedError

        if act_layer == 'GELU':
            act_layer = nn.GELU
        elif act_layer == 'RELU':
            act_layer = partial(nn.ReLU, inplace=True)
        else:
            raise NotImplementedError

        if not fork_feat:
            self.num_classes = num_classes
        self.num_stages = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_stages - 1))
        self.mlp_ratio = mlp_ratio
        self.depths = depths

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size,
            patch_stride=patch_stride,
            in_chans=in_chans,
            embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None
        )

        # stochastic depth decay rule###################SVAG
        n_blocks = sum(global_blocks) + sum(depths)#######标记
        dpr = [x.item()
               for x in torch.linspace(0, drop_path_rate, n_blocks)]
        dpr_idx = 0#####标记

        # build layers
        stages_list = []
        for i_stage in range(self.num_stages):
            stage = BasicStage(dim=int(embed_dim * 2 ** i_stage),
                               n_div=n_div,
                               depth=depths[i_stage],
                               mlp_ratio=self.mlp_ratio,
                               drop_path=dpr[sum(depths[:i_stage]):sum(depths[:i_stage + 1])],
                               layer_scale_init_value=layer_scale_init_value,
                               norm_layer=norm_layer,
                               act_layer=act_layer,
                               pconv_fw_type=pconv_fw_type
                               )
            dpr_idx += 1########标记
            stages_list.append(stage)

            # patch merging layer
            if i_stage < self.num_stages - 1:
                stages_list.append(
                    PatchMerging(patch_size2=patch_size2,
                                 patch_stride2=patch_stride2,
                                 dim=int(embed_dim * 2 ** i_stage),
                                 norm_layer=norm_layer)
                )
##########################################################################SVGA
        self.tras = Downsample(self.num_features, global_channels[0])  # transition from local to global

        self.backbone = nn.ModuleList([])
        for i in range(len(global_blocks)):
            if i > 0:
                self.backbone.append(Downsample(global_channels[i - 1], global_channels[i]))
            for j in range(global_blocks[i]):
                self.backbone += [nn.Sequential(
                    Grapher(global_channels[i], drop_path=dpr[dpr_idx], K=K),
                    #FFN(global_channels[i], global_channels[i]*4 , drop_path=dpr[dpr_idx])
                )
                ]
                dpr_idx += 1
################################################################################
        self.stages = nn.Sequential(*stages_list)

        self.fork_feat = fork_feat

        if self.fork_feat:
            self.forward = self.forward_det
            # add a norm layer for each output
            self.out_indices = [0, 2, 4, 6]
            for i_emb, i_layer in enumerate(self.out_indices):
                if i_emb == 0 and os.environ.get('FORK_LAST3', None):
                    raise NotImplementedError
                else:
                    layer = norm_layer(int(embed_dim * 2 ** i_emb))
                layer_name = f'norm{i_layer}'
                self.add_module(layer_name, layer)
        else:
            self.forward = self.forward_cls
            # Classifier head
            self.avgpool_pre_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(global_channels[0], feature_dim, 1, bias=False),
                act_layer()
            )
            self.head = nn.Linear(feature_dim, num_classes) \
                if num_classes > 0 else nn.Identity()

        self.apply(self.cls_init_weights)
        self.init_cfg = copy.deepcopy(init_cfg)
        if self.fork_feat and (self.init_cfg is not None or pretrained is not None):
            self.init_weights()

    def cls_init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # init for mmdetection by loading imagenet pre-trained weights
    def init_weights(self, pretrained=None):
        logger = get_root_logger()
        if self.init_cfg is None and pretrained is None:
            logger.warn(f'No pre-trained weights for '
                        f'{self.__class__.__name__}, '
                        f'training start from scratch')
            pass
        else:
            assert 'checkpoint' in self.init_cfg, f'Only support ' \
                                                  f'specify `Pretrained` in ' \
                                                  f'`init_cfg` in ' \
                                                  f'{self.__class__.__name__} '
            if self.init_cfg is not None:
                ckpt_path = self.init_cfg['checkpoint']
            elif pretrained is not None:
                ckpt_path = pretrained

            ckpt = _load_checkpoint(
                ckpt_path, logger=logger, map_location='cpu')
            if 'state_dict' in ckpt:
                _state_dict = ckpt['state_dict']
            elif 'model' in ckpt:
                _state_dict = ckpt['model']
            else:
                _state_dict = ckpt

            state_dict = _state_dict
            missing_keys, unexpected_keys = \
                self.load_state_dict(state_dict, False)

            # show for debug
            print('missing_keys: ', missing_keys)
            print('unexpected_keys: ', unexpected_keys)
######################################改动
    def forward_cls(self, x):
        # output only the features of last layer for image classification
        global graph########
        x_iq = self.patch_embed(x)
        x = self.stages(x_iq)
       # print(x.shape)
        # x = self.tras(x)######
        for i in range(len(self.backbone)):#####
            x, graph = self.backbone[i](x)#####
        x = self.avgpool_pre_head(x)
        # B C 1 1###########
        x_tsne = torch.flatten(x, 1)
        x = x_tsne
        #print(x_tsne.shape)
        #x = x_tsne
        #print(x.shape)
        #x = self.head(x_tsne)
        return x, x_tsne
####################################################
    def forward_det(self, x: Tensor) -> Tensor:
        # output the features of four stages for dense prediction
        x = self.patch_embed(x)
        outs = []
        for idx, stage in enumerate(self.stages):
            x = stage(x)
            if self.fork_feat and idx in self.out_indices:
                norm_layer = getattr(self, f'norm{idx}')
                x_out = norm_layer(x)
                outs.append(x_out)

        return outs

###############################################
def fasternet(**kwargs):
    model = PGNet(**kwargs)
    return model


def PGNet_AMC(num_classes=11, **kwargs):
    model = PGNet(
        num_classes=11,
        mlp_ratio=2,
        K=2,
        global_channels=[32],
        global_blocks=[1],
        embed_dim=16,
        depths=[1, 1],
        feature_dim=128,
        patch_size=(2, 1),
        patch_stride=(2, 1),
        patch_size2=(2, 1),  # for subsequent layers
        patch_stride2=(2, 1),
        layer_scale_init_value=0,  # no layer scale
        drop_path_rate=0.2,
        norm_layer='BN',
        act_layer='GELU',
        n_div=4,

    )
    return model


class MultiChannelPGNet(nn.Module):
    def __init__(self, num_classes=None, d_model=128, num_heads=4,**kwargs):
        super(MultiChannelPGNet, self).__init__()
        self.d_k = 128
        self.channel = PGNet_AMC(num_classes=11, **kwargs)  # 设置为0，避免提前分类
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads)
        self.final_fc = nn.Linear(128, num_classes)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=0.5)
        self.fc1 = nn.Linear(256,128)
        self.fc = nn.Linear(128, 11)
        # self.gru_iq = nn.GRU(input_size=2, hidden_size=d_model, num_layers=2, batch_first=True)#, bidirectional= True)
        # self.gru_ap = nn.GRU(input_size=2, hidden_size=d_model, num_layers=2, batch_first=True)#,bidirectional=True)
        # self.gru_fft = nn.GRU(input_size=2, hidden_size=d_model, num_layers=2, batch_first=True)#, bidirectional=True)

    def forward(self, x):
        #print(x.shape)
        x_iq = x[:,:,:,:2]
        x_ap = x[:,:,:,2:4]
        x_fft = x[:,:,:,4:6]
        # x_iq = x_iq.reshape(x_iq.shape[0],x_iq.shape[2],x_iq.shape[3])
        # x_ap = x_ap.reshape(x_ap.shape[0],x_ap.shape[2],x_ap.shape[3])
        # x_fft = x_fft.reshape(x_fft.shape[0],x_fft.shape[2],x_fft.shape[3])
        #print(x_iq.shape)
        #print(x_iq.shape, x_ap.shape, x_fft.shape)
        # x_iq, _ = self.gru_iq(x_iq)
        # x_ap, _ = self.gru_ap(x_ap)
        # x_fft, _ = self.gru_fft(x_fft)
        # print(x_iq.shape, x_ap.shape, x_fft.shape)
        # def process_channel(tsne):
        #     # Reshape
        #     tsne = tsne.reshape(tsne.shape[0], 1,tsne.shape[1])
        #     #print(tsne.shape)# (batch_size, seq_len, d_model)
        #     attention_output,_ = self.attn(tsne,tsne,tsne)
        #     #tsne = torch.cat([attention_output, tsne], dim=1)
        #     tsne = torch.add(tsne, attention_output)
        #     #print(tsne.shape)
        #     #tsne = self.layer_norm(tsne)
        #     return tsne

        x_iq,tsne_iq = self.channel(x_iq)
        x_fft,tsne_fft = self.channel(x_fft)
        x_iq = torch.cat((x_iq, x_fft), dim=-1)
        x_iq =self.fc1(x_iq)
        x_iq = torch.relu(x_iq)
        x_iq = self.fc(x_iq)
        #print(x_iq.shape)
        #x_ap,tsne_ap = self.channel(x_ap)
        #x_fft,tsne_fft = self.channel(x_fft)
        #print(x_iq.shape,tsne_iq.shape)
        # x_iq =x_iq.reshape(1,-1,x_iq.shape[1])
        # x_ap = x_ap.reshape(1,-1,x_ap.shape[1])
        # x_fft=x_fft.reshape(1,-1,x_fft.shape[1])
        # print(x_iq.shape,tsne_iq.shape)
        # tsne_iq = process_channel(x_iq)
        # tsne_ap = process_channel(x_ap)
        # tsne_fft = process_channel(x_fft)
        # tsne_iq = tsne_iq.reshape(tsne_iq.shape[1], tsne_iq.shape[0],-1)
        # tsne_ap = tsne_ap.reshape(tsne_ap.shape[1], tsne_ap.shape[0],-1)
        # tsne_fft = tsne_fft.reshape(tsne_fft.shape[1],tsne_fft.shape[0],-1)
        # # print(tsne_iq.shape)
        # attention_ap, _ = self.attn(x_ap, x_iq, x_iq)
        # attention_fft, _ = self.attn(x_fft,x_iq, x_iq)
        # attention_iq,_ = self.attn(x_iq, x_iq, x_iq)
        #print(attention_ap.shape,attention_fft.shape)
        # print(attention_ap.shape, attention_fft.shape, attention_iq.shape)
        #attn_output = torch.cat([tsne_iq,tsne_ap,tsne_fft], dim=2)
        #attn_output = tri_modal_co_attention(x_iq,x_ap,x_fft,128)
        #print(attn_output.shape)
        # #attn_output, _ = self.attn(attn_output, attn_output, attn_output)
        # #attention_output = self.layer_norm(attention_output + combined_features)
        #attn_output = attn_output.reshape(attn_output.shape[1],attn_output.shape[2])
        #attn_output = torch.flatten(attn_output,1)
        #x_iq = x_iq.reshape(x_iq.shape[1],1,x_iq.shape[-1],x_iq.shape[0])
        #out, tsne = self.channel(attn_output)
        #tsne_iq = torch.flatten(q_iq,1)
        #attn_output = self.dropout(attn_output)
        #out = self.final_fc(x_iq)
        #tsne_iq =out
        return x_iq,tsne_iq

def fasternet_multi_channel(**kwargs):
    model = MultiChannelPGNet(**kwargs)
    return model
