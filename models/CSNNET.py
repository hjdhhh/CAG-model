# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from os.path import samefile
import torch
import torch.nn as nn
from click.core import batch
import  numpy as np
from fontTools.misc.iterTools import batched
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from functools import partial
from typing import List
from torch import Tensor
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
from torchvision.models import densenet
import copy
import os
from torch_geometric.utils import dense_to_sparse
import scipy.linalg
from scipy import io
from scipy.spatial.distance import pdist
from scipy.spatial.distance import squareform
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool
from models.layers import GraphAttentionLayer, SpGraphAttentionLayer
from models.layers_GCN import GraphConvolution
from models.model import Polynormer
from torch_geometric.data import Data, Batch
from torch_geometric.nn import GCNConv, knn_graph
from torch_geometric.data import Batch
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
    #print(attn_weights_iq.shape)

    attn_weights_iq = F.softmax(attn_weights_iq, dim=-1)
    attn_weights_ap = F.softmax(attn_weights_ap, dim=-1)
    attn_weights_fft = F.softmax(attn_weights_fft, dim=-1)
    #print(attn_weights_iq.shape)

    attn_output_iq = torch.matmul(attn_weights_iq, value_iq)
    attn_output_ap = torch.matmul(attn_weights_ap, value_iq)
    attn_output_fft = torch.matmul(attn_weights_fft, value_iq)
    #print(attn_output_iq.shape)

    attn_output_concat = torch.cat([attn_output_iq, attn_output_ap, attn_output_fft], dim=1)
    #print(attn_output_concat.shape)
    # 返回拼接后的输出
    return attn_output_concat

class GCN(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GCN, self).__init__()

        self.gc1 = GraphConvolution(nfeat, nhid)  # 构建第一层 GCN
        # self.gc2 = GraphConvolution(nhid, nclass) # 构建第二层 GCN
        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        # x = self.gc2(x, adj)
        return F.log_softmax(x, dim=1)

class GAT(nn.Module):
    def __init__(self, nfeat, nhid, nclass, dropout, alpha, nheads):
        """Dense version of GAT."""
        super(GAT, self).__init__()
        self.dropout = dropout

        self.attentions = [GraphAttentionLayer(nfeat, nhid, dropout=dropout, alpha=alpha, concat=True) for _ in
                           range(nheads)]
        for i, attention in enumerate(self.attentions):
            self.add_module('attention_{}'.format(i), attention)

        self.out_att = GraphAttentionLayer(nhid * nheads, nclass, dropout=dropout, alpha=alpha,
                                           concat=False)  # 第二层(最后一层)的attention layer

    def forward(self, x, adj):
        #x = F.dropout(x, self.dropout, training=self.training)
        x = torch.cat([att(x, adj) for att in self.attentions], dim=1)#(b*w,128)(b*w,b*w)
        #print(x.shape)# 将每层attention拼接
        #x = F.dropout(x, self.dropout, training=self.training)
        #print(x.shape)
        x = F.relu(self.out_att(x, adj))  # 第二层的attention layer
        #print(x.shape)
        return F.log_softmax(x, dim=1)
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
        x = x.clone()   # !!! Keep the original input intact for the residual connection later
        x[:, :self.dim_conv3, :, :] = self.partial_conv3(x[:, :self.dim_conv3, :, :])

        return x

    def forward_split_cat(self, x: Tensor) -> Tensor:
        # for training/inference
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        x1 = self.partial_conv3(x1)
       # print(x1.shape)
        #print(x2.shape)
        x = torch.cat((x1, x2), 1)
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
            nn.Conv2d(dim, mlp_hidden_dim, 1, bias=False),
            norm_layer(mlp_hidden_dim),
            act_layer(),
            nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False)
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
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_stride, bias=False)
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


class FasterNet(nn.Module):

    def __init__(self,
                 in_chans=1,
                 num_classes=None,
                 embed_dim=96,
                 depths=(1, 2, 8, 2),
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

        # stochastic depth decay rule
        dpr = [x.item()
               for x in torch.linspace(0, drop_path_rate, sum(depths))]
        dpr_idx = 0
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
            dpr_idx += 1
            stages_list.append(stage)
            # patch merging layer
            if i_stage < self.num_stages - 1:
                stages_list.append(
                    PatchMerging(patch_size2=patch_size2,
                                 patch_stride2=patch_stride2,
                                 dim=int(embed_dim * 2 ** i_stage),
                                 norm_layer=norm_layer)
                )
        print(dpr_idx)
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
                nn.Conv2d(self.num_features, 128, 1, bias=False),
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

    def forward_cls(self, x):
        # output only the features of last layer for image classification
        x = self.patch_embed(x)
        x = self.stages(x)
        # print(x.shape)
        tsne = x
        #x = self.avgpool_pre_head(x)  # B C 1 1
        #x = torch.flatten(x, 1)
        #x = self.head(x)

        return x,tsne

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
class MRConv4d(nn.Module):
    """
    Max-Relative Graph Convolution (Paper: https://arxiv.org/abs/1904.03751) for dense data type

    K is the number of superpatches, therefore hops equals res // K.
    """

    def __init__(self, in_channels, out_channels, K=2):
        super(MRConv4d, self).__init__()
        self.nn = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, 1),
            nn.BatchNorm2d(in_channels * 2),
            nn.GELU()
        )
        self.K = K

    def forward(self, x):
        B, C, H, W = x.shape

        x_j = x - x
        for i in range(self.K, H, self.K):
            x_c = x - torch.cat([x[:, :, -i:, :], x[:, :, :-i, :]], dim=2)
            x_j = torch.max(x_j, x_c)
        for i in range(self.K, W, self.K):
            x_r = x - torch.cat([x[:, :, :, -i:], x[:, :, :, :-i]], dim=3)
            x_j = torch.max(x_j, x_r)

        x = torch.cat([x, x_j], dim=1)
        graphs = x####改动
        return self.nn(x), graphs


class Grapher(nn.Module):
    """
    Grapher module with graph convolution and fc layers
    """

    def __init__(self, in_channels, drop_path=0.0, K=2):
        super(Grapher, self).__init__()
        self.channels = in_channels
        self.K = K

        self.fc1 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )
        self.graph_conv = MRConv4d(in_channels, in_channels * 2, K=self.K)
        self.fc2 = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1, stride=1, padding=0),
            nn.BatchNorm2d(in_channels),
        )  # out_channels back to 1x}
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        _tmp = x
        x = self.fc1(x)
        x, graphs = self.graph_conv(x)#####改动
        x = self.fc2(x)
        x = self.drop_path(x) + _tmp

        return x, graphs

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

def fasternet(**kwargs):
    model = FasterNet(**kwargs)
    return model

def PGNNet(num_classes=11, **kwargs):
    model = FasterNet(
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
    def __init__(self, num_classes=None,act_layer='GELU',feature_dim=128, d_model=128, num_heads=4, mlp_ratio=2.,patch_norm=True,
        embed_dim=16,
        depths=[1, 1],fork_feat=False,**kwargs):
        super(MultiChannelPGNet, self).__init__()
        self.d_k = 128
        self.channel = PGNNet(num_classes=11, **kwargs)
        self.attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads)
        self.final_fc = nn.Linear(384, num_classes)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=0.5)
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
        self.avgpool_pre_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, 128, 1, bias=False),
            act_layer()
        )
        self.fc1 = nn.Linear(12288, 128)  # 隐藏层
        self.fc2 = nn.Linear( 704,num_classes) \
            if num_classes > 0 else nn.Identity()
        self.gru = nn.GRU(42,hidden_size=64,batch_first= True,num_layers=2, bidirectional=False,dropout=0.5)
        self.graph = GAT(nfeat=64,
                         nhid=8,
                         nclass=64,
                         dropout=0.5,
                         nheads=3,
                         alpha=0.2
                         )
        #self.Polynormer = Polynormer(32,128,11,3,2,0.15,0.5,0.5,1,beta=-1.0,pre_ln='store_true')

        # self.conv1=nn.Conv2d(1, 64, padding=(1,1), kernel_size=(3, 3), stride=(1, 1), bias=False)
        # self.pool1 =nn.MaxPool2d(kernel_size=(2,1), stride=(2,1))
        # self.conv2=nn.Conv2d(64, 32, (3, 3), stride=(1, 1), padding=(1,1), bias=False)
        # self.pool2 =nn.MaxPool2d(kernel_size=(1,2), stride=(1,2))
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(1, 3), stride=(1, 1),
                               padding=(0, 1))  # 1, 2, 128 -> 1, 16, 2, 128
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=(3, 1), stride=(3, 1))  # 1, 16, 2, 128 -> 1, 16, 2, 64
        self.conv2 = nn.Conv2d(64, 64, kernel_size=1, stride=1, padding=0)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=(1,3), stride=(1,1), padding=(0,1))
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=(3, 1), stride=(3, 1))
        self.conv4 = nn.Conv2d(32, 32, kernel_size=(1,1), stride=(1,1), padding=(1,1))
    def forward(self, x):
        #print(x.shape)
        x_iq = x[:,:,:,:2]
        x_ap = x[:,:,:,4:]
        x_fft = x[:,:,:,2:4]
        #x = torch.cat((x_iq,x_ap),-1)
        #x_iq = x_iq.reshape(x_iq.shape[0],x_iq.shape[2],x_iq.shape[3])
        #x_ap = x_ap.reshape(x_ap.shape[0],1,x_ap.shape[3],x_ap.shape[2])
        #x_fft = x_fft.reshape(x_fft.shape[0],x_fft.shape[3],x_fft.shape[2])
        x1, tsne_iq = self.channel(x_iq)
        #graph_level_representation = global_mean_pool(batched_output, batched_graph.batch)
        #x = torch.cat((x1,x2),dim=1)
        #x = x.reshape(x.shape[0],x.shape[1],x.shape[2]*x.shape[3])
        x3,tsne_fft = self.channel(x_fft)
        x_ap = self.conv1(x_ap)
        x_ap = self.bn1(x_ap)
        x_ap = torch.relu(x_ap)
        x2 = self.pool(x_ap)
        #print(x2.shape)
        #x2 = self.pool2(x_ap)
        #x_fft = self.conv1(x_fft)
        #x_fft = self.bn1(x_fft)
        #x_fft = torch.relu(x_fft)
        #x_fft = self.pool(x_fft)
        #x3 = self.pool(x_fft)
        #x4 = torch.cat([x2, x3], dim=1)
       # print(x4.shape)
        #x4 = self.conv2(x4)
        #x4 = self.bn2(x4)
        #x = torch.relu(x4)
        #print(x.shape)
        # x4 = self.conv3(x4)
        # #print(x4.shape)
        # x4 = self.bn3(x4)
        # x4 = torch.relu(x4)
        # x4 = self.pool3(x4)
        # print(x4.shape)
        #x_fft = self.conv1(x_fft)
        #x_fft = torch.relu(x_fft)
        #x = torch.cat((x_iq,x_ap,x_fft),1)
        #x = self.conv2(x_ap)
        #x = torch.relu(x)
        #print(x.shape)
        #print(x.shape)
        #x = x.reshape(x_iq.shape[0],x.shape[1],-1)
        #print(x.shape)
        #x,_= self.gru(x)
        #print(x.shape)
        #x = x.reshape(x_iq.shape[0],4,400)
        #print(x.shape)
        #x = torch.flatten(x, start_dim=1)
        #x = self.fc1(x)
        #x = torch.relu(x)
        #x = self.fc2(x)

        #x = nn.AdaptiveAvgPool2d(2)(x)
        #print(x.shape)
        #x_ap,tsne_iq= self.channel(x_ap)
        #x_ap = nn.AdaptiveAvgPool2d(2)(x_ap)
        #x_fft,tsne_fft= self.channel(x_fft)
        #x_fft = nn.AdaptiveAvgPool2d(2)(x_fft)
        #x_ap, _ = self.gru(x_ap)
        #x_fft, _ = self.gru(x_fft)
        #print(x_iq.shape, x_ap.shape, x_fft.shape)
        # def process_channel(tsne):
        #     tsne = tsne.reshape(tsne.shape[0], tsne.shape[3],tsne.shape[1],tsne.shape[2])
        #     return tsne
        #x = x_iq
        #print(x_iq.shape)
        #attn_output = attn_output.reshape(attn_output.shape[0], attn_output.shape[2],attn_output.shape[1])
        #x = torch.cat((x_iq,x_fft),dim=3)
        #x,_ = self.channel(x_fft)
        #x = self.avgpool_pre_head(x1)
        #x = self.fc2(x)
        #tsne = x1
        #x2,_ = self.channel(x_ap)
        #x,_ = self.channel(x_fft)
        #x1 = x1.permute(0, 1,2).contiguous().view(-1, 64)
        #x4 = x4.permute(0,2,3,1).contiguous().view(x4.shape[0], -1, x4.shape[1])
        #print(x4.shape)
        #x3 = x3.permute(2, 3, 0, 1).contiguous().view(-1, x3.shape[0], 32)
        #x = torch.cat((x1, x2, x3), dim=1)
        # x2 = self.avgpool_pre_head(x2)
        # x2 = x2.reshape(x2.shape[0],1,128)
        #print(x.shape)
        #x1 = F.dropout(x1,0.5)
        # x1,_= self.attn(x1,x1,x1)
        # x2,_ = self.attn(x2,x2,x2)
        # x3,_ = self.attn(x3,x3,x3)
        # x4,_ = self.attn(x2,x1,x1)
        # x5,_ = self.attn(x3,x1,x1)
        # x1 = x1.permute(1, 2, 0)
        # x3 = x3.permute(1, 2, 0)
        # x2 = x2.permute(1, 2, 0)
        #x = tri_modal_co_attention(x1,x2,x4, 64)
        #x = torch.cat((x1,x4,x5),0)
        #print(x.shape)
        #x = x4.permute(1, 2, 0)
        #print(x.shape)
        #x = nn.BatchNorm2d(96)(x)
        #x = torch.dropout(x,0.5,self.training)
        #x = x.permute(0, 1, 2, 3).contiguous().view( x.shape[0],x.shape[1],-1)#x1
        #x = self.avgpool_pre_head(x)
        #x,_= self.gru(x)
        #print(x_iq.shape)
        #x = x[:,-1,:]
        #print(x.shape)
        #print(x1.shape)

        # x2,_ = self.gru(x2)
        # x3,_ = self.gru(x3)
        #print(x1.shape)
        #x = tri_modal_co_attention(x1,x2,x3,64)
        #x,_ = self.gru(x1)
        #print(x.shape)#x = self.attn(x1,x2,x3)

        # graph_listap = []
        # num_nodes = 128
        # phase_threshold = 0.2
        #
        # for i in range(x.shape[0]):  # 使用x.shape[0]来确定批处理大小
        #     # 提取当前样本的节点特征和相位
        #     node_features = x_iq[i]  # 假设最后一列是相位
        #     phases = x_iq[i, :, -1]
        #     # 计算相位差矩阵
        #     phase_diff_matrix = torch.abs(phases.unsqueeze(1) - phases.unsqueeze(0))
        #     # 根据相位差阈值创建边索引
        #     edge_indices = (phase_diff_matrix <= phase_threshold).nonzero(as_tuple=True)
        #     # 移除自环
        #     mask = edge_indices[0] != edge_indices[1]
        #     edge_indices = (edge_indices[0][mask], edge_indices[1][mask])
        #     # 创建图数据对象
        #     graph = Data(x=node_features, edge_index=torch.stack(edge_indices, dim=0))
        #     graph_listap.append(graph)
        #
        # # 将多个图合并成一个批次
        # batch_graph = Batch.from_data_list(graph_listap)
        # batch_graph = batch_graph.to('cuda')
        # # # #print("batch_graph.x shape:", batch_graph.x.shape)
        # x = self.Polynormer(batch_graph.x,batch_graph.edge_index)
        # #print(x[0].shape)

        # graph_listiq = []
        # num_nodes = 42
        # for i in range(x_iq.shape[0]):
        #     # 提取当前样本的节点特征
        #     node_features = x4[i]
        #     #创建边索引：假设节点之间形成一个完全图
        #     edge_index = torch.tensor([
        #         [i, j] for i in range(num_nodes) for j in range(num_nodes) if i != j
        #     ]).t()
        #     # edge_index = torch.tensor([
        #     #     [j for j in range(num_nodes - 1)],  # 源节点
        #     #     [j + 1 for j in range(num_nodes - 1)]  # 目标节点
        #     # ])
        #     # edge_index = torch.tensor([
        #     #     [j for j in range(num_nodes - 1)] + [j + 1 for j in range(num_nodes - 1)],  # 源节点
        #     #     [j + 1 for j in range(num_nodes - 1)] + [j for j in range(num_nodes - 1)]  # 目标节点
        #     # ])
        #
        #     # 创建图数据对象
        #     graph = Data(x=node_features, edge_index=edge_index)
        #     graph_listiq.append(graph)
        # # 将多个图合并成一个批次
        # batch_graph = Batch.from_data_list(graph_listiq)
        # batch_graph = batch_graph.to('cuda')
        # # #print("batch_graph.x shape:", batch_graph.x.shape)
        #x = self.Polynormer(batched_graph.x,batched_graph.edge_index)
        # #print(x.shape)
        # x = x.reshape(x_iq.shape[0],-1)  # 增加一个通道维度
        # graph_list = []
        # num_nodes = 32
        #
        # # 确保所有操作都在CPU上进行
        # with torch.no_grad():
        #     for i in range(x_iq.shape[0]):
        #         # 提取当前样本的节点特征
        #         node_features = x[i].to('cpu')  # 确保节点特征在CPU上
        #
        #         edge_index = torch.tensor([
        #             [i, j] for i in range(num_nodes) for j in range(num_nodes) if i != j
        #         ], dtype=torch.long).t().contiguous()
        #
        #         # 创建图数据对象
        #         graph = Data(x=node_features, edge_index=edge_index)
        #         graph_list.append(graph)
        #
        #     # 将多个图合并成一个批次，并保持在CPU上
        #     batch_graph = Batch.from_data_list(graph_list)
        #
        # # 将整个批次移动到GPU上
        # batch_graph = batch_graph.to('cuda')
        # x = self.Polynormer(batch_graph.x, batch_graph.edge_index)
        # # #print(x.shape)
        # x = x.reshape(x_iq.shape[0],-1)  # 增加一个通道维度
        #x = x.reshape(x_iq.shape[0],64,64,6)
        #x = self.avgpool_pre_head(x)

        #x = x[:,-1,:]
        #print(x.shape)
        x = batched_output.reshape(x_iq.shape[0],-1)
       #  #x = torch.flatten(x, 1)
       #  #  #x_ap = x_ap.reshape(x_ap.shape[0],2,64)
       # #  #x_fft = x_fft.reshape(x_fft.shape[0],2,64)
       # #  #x = torch.cat([x_iq,x_fft],dim=1)
       # #  #print(x.shape)
       # #  #x =x_iq
       # #  #print(x.shape)
       # #  #x = self.Polynormer(x,edge_index)
       # # # print(x.shape)
        #x = batched_output.reshape(x_iq.shape[0],-1)
       # print(x.shape)
        #x = self.avgpool_pre_head(graph_level_representation)
        x = torch.flatten(x, 1)
        tsne = x
        #x = self.fc1(x)
        #x = torch.relu(x)
        #print(x.shape)
        #tsne = x
        #x = torch.flatten(x, 1)
        # batchsize classes
        out = self.fc2(x)
        #out =x3

        #attn_output = attn_output[:,-1,:]
        #print(attn_output.shape)
        #print(attn_output.shape)
        #x = Dense(classes, activation='softmax', name='softmax')(x)

        #attn_output = self.channel(attn_output)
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
        #x = self.avgpool_pre_head(attn_output)  # B C 1 1
        #print(x.shape)
        #x = torch.flatten(x,1)
        # x = self.avgpool_pre_head(x_iq)  # B C 1 1
        #x = torch.flatten(attn_output, 1)
        # x = self.head(x)
        #x = attn_output.reshape([attn_output.shape[0],60,60,2])
        #print(x.shape)# 应用 ReLU 激活
        #x = self.fc2(attn_output)
        #x = self.head(attn_output)
        #tsne_iq =out
        return out,tsne
def fasternet_multi_channel(**kwargs):
    model = MultiChannelPGNet(**kwargs)
    return model
