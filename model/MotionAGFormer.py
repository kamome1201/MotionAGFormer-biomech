from collections import OrderedDict

import torch
from torch import nn
from timm.models.layers import DropPath

from model.modules.attention import Attention
from model.modules.graph import GCN
from model.modules.mlp import MLP
from model.modules.tcn import MultiScaleTCN

from model.modules.rwkv_block import RWKVTemporalMixer # ===== ===== ===== [added this line in 20260417] ===== ===== =====


# ===== ===== ===== [added as follows 20260422] for adding bone-length deviation into fusion block ===== ===== =====
H36M_PARENTS = {
    0: -1,   # root
    1: 0, 2: 1, 3: 2,
    4: 0, 5: 4, 6: 5,
    7: 0, 8: 7, 9: 8, 10: 9,
    11: 8, 12: 11, 13: 12,
    14: 8, 15: 14, 16: 15,
}
# ===== ===== ===== [added as above 20260422] for adding bone-length deviation into fusion block ===== ===== =====


class AGFormerBlock(nn.Module):
    """
    Implementation of AGFormer block.
    """

    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop=0., drop_path=0.,
                 num_heads=8, qkv_bias=False, qk_scale=None, use_layer_scale=True, layer_scale_init_value=1e-5,
                 mode='spatial', mixer_type="attention", use_temporal_similarity=True,
                 temporal_connection_len=1, neighbour_num=4, n_frames=243):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        """
        if mixer_type == 'attention':
            self.mixer = Attention(dim, dim, num_heads, qkv_bias, qk_scale, attn_drop,
                                   proj_drop=drop, mode=mode)
        elif mixer_type == 'graph':
            self.mixer = GCN(dim, dim,
                             num_nodes=17 if mode == 'spatial' else n_frames,
                             neighbour_num=neighbour_num,
                             mode=mode,
                             use_temporal_similarity=use_temporal_similarity,
                             temporal_connection_len=temporal_connection_len)
        elif mixer_type == "ms-tcn":
            self.mixer = MultiScaleTCN(in_channels=dim, out_channels=dim)
        else:
            raise NotImplementedError("AGFormer mixer_type is either attention or graph")
        """
        # ===== ===== ===== [added as follows 20260417] ===== ===== =====
        if mixer_type == 'attention':
            self.mixer = Attention(dim, dim, num_heads, qkv_bias, qk_scale, attn_drop,
                                   proj_drop=drop, mode=mode)
        elif mixer_type == 'graph':
            self.mixer = GCN(dim, dim,
                             num_nodes=17 if mode == 'spatial' else n_frames,
                             neighbour_num=neighbour_num,
                             mode=mode,
                             use_temporal_similarity=use_temporal_similarity,
                             temporal_connection_len=temporal_connection_len)
        elif mixer_type == "ms-tcn":
            self.mixer = MultiScaleTCN(in_channels=dim, out_channels=dim)
        elif mixer_type == "rwkv":
            assert mode == "temporal", "RWKVTemporalMixer is only for temporal mode"
            self.mixer = RWKVTemporalMixer(dim)
        else:
            raise NotImplementedError("AGFormer mixer_type is either attention or graph or ms-tcn or rwkv")
        # ===== ===== ===== [added as above 20260417] ===== ===== =====

        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim,
                       act_layer=act_layer, drop=drop)

        # The following two techniques are useful to train deep GraphFormers.
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.use_layer_scale = use_layer_scale
        if use_layer_scale:
            self.layer_scale_1 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            self.layer_scale_2 = nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)

    def forward(self, x):
        """
        x: tensor with shape [B, T, J, C]
        """
        if self.use_layer_scale:
            x = x + self.drop_path(
                self.layer_scale_1.unsqueeze(0).unsqueeze(0)
                * self.mixer(self.norm1(x)))
            x = x + self.drop_path(
                self.layer_scale_2.unsqueeze(0).unsqueeze(0)
                * self.mlp(self.norm2(x)))
        else:
            x = x + self.drop_path(self.mixer(self.norm1(x)))
            x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class MotionAGFormerBlock(nn.Module):
    """
    Implementation of MotionAGFormer block. It has two ST and TS branches followed by adaptive fusion.
    """

    def __init__(self, dim, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop=0., drop_path=0.,
                 num_heads=8, use_layer_scale=True, qkv_bias=False, qk_scale=None, layer_scale_init_value=1e-5,
                 # use_adaptive_fusion=True, hierarchical=False, use_temporal_similarity=True, # ===== ===== ===== [changed in 20260417] ===== ===== =====
                 use_adaptive_fusion=True, use_motion_fusion=False, use_rwkv_temporal=False, hierarchical=False, use_temporal_similarity=True,
                 temporal_connection_len=1, use_tcn=False, graph_only=False, neighbour_num=4, n_frames=243):
        super().__init__()
        self.hierarchical = hierarchical
        dim = dim // 2 if hierarchical else dim

        # ST Attention branch
        self.att_spatial = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads, qkv_bias,
                                         qk_scale, use_layer_scale, layer_scale_init_value,
                                         mode='spatial', mixer_type="attention",
                                         use_temporal_similarity=use_temporal_similarity,
                                         neighbour_num=neighbour_num,
                                         n_frames=n_frames)
        """
        self.att_temporal = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads, qkv_bias,
                                          qk_scale, use_layer_scale, layer_scale_init_value,
                                          mode='temporal', mixer_type="attention",
                                          use_temporal_similarity=use_temporal_similarity,
                                          neighbour_num=neighbour_num,
                                          n_frames=n_frames)
        """
        # ===== ===== ===== [added as follows 20260417] ===== ===== =====
        temporal_mixer = "rwkv" if use_rwkv_temporal else "attention"

        self.att_temporal = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads, qkv_bias,
                                          qk_scale, use_layer_scale, layer_scale_init_value,
                                          mode='temporal', mixer_type=temporal_mixer,
                                          use_temporal_similarity=use_temporal_similarity,
                                          neighbour_num=neighbour_num,
                                          n_frames=n_frames)
        # ===== ===== ===== [added as above 20260417] ===== ===== =====

        # ST Graph branch
        if graph_only:
            self.graph_spatial = GCN(dim, dim,
                                     num_nodes=17,
                                     mode='spatial')
            if use_tcn:
                self.graph_temporal = MultiScaleTCN(in_channels=dim, out_channels=dim)
            else:
                self.graph_temporal = GCN(dim, dim,
                                          num_nodes=n_frames,
                                          neighbour_num=neighbour_num,
                                          mode='temporal',
                                          use_temporal_similarity=use_temporal_similarity,
                                          temporal_connection_len=temporal_connection_len)
        else:
            self.graph_spatial = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads,
                                               qkv_bias,
                                               qk_scale, use_layer_scale, layer_scale_init_value,
                                               mode='spatial', mixer_type="graph",
                                               use_temporal_similarity=use_temporal_similarity,
                                               temporal_connection_len=temporal_connection_len,
                                               neighbour_num=neighbour_num,
                                               n_frames=n_frames)
            self.graph_temporal = AGFormerBlock(dim, mlp_ratio, act_layer, attn_drop, drop, drop_path, num_heads,
                                                qkv_bias,
                                                qk_scale, use_layer_scale, layer_scale_init_value,
                                                mode='temporal', mixer_type="ms-tcn" if use_tcn else 'graph',
                                                use_temporal_similarity=use_temporal_similarity,
                                                temporal_connection_len=temporal_connection_len,
                                                neighbour_num=neighbour_num,
                                                n_frames=n_frames)


# ===== ===== ===== [added as follows 20260409] ===== ===== =====
#        self.use_adaptive_fusion = use_adaptive_fusion
#        if self.use_adaptive_fusion:
#            self.fusion = nn.Linear(dim * 2, 2)
#            self._init_fusion()

        self.use_adaptive_fusion = use_adaptive_fusion
        self.use_motion_fusion = use_motion_fusion

        # if self.use_motion_fusion:
        #     self.motion_dim = 8
        #     self.motion_proj = nn.Sequential(
        #         nn.Linear(1, self.motion_dim),
        #         nn.GELU(),
        #         nn.Linear(self.motion_dim, self.motion_dim),
        #     )

        # if self.use_motion_fusion:
        #     self.motion_in_dim = 2   # vel_mag, acc_mag
        #     self.motion_dim = 8
        #     self.motion_proj = nn.Sequential(
        #         nn.Linear(self.motion_in_dim, self.motion_dim),
        #         nn.GELU(),
        #         nn.Linear(self.motion_dim, self.motion_dim),
        #     )

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        # if self.use_motion_fusion:
        #     self.motion_in_dim = 3   # vel_mag, acc_mag, bone_dev
        #     self.motion_dim = 8
        #     self.motion_proj = nn.Sequential(
        #         nn.Linear(self.motion_in_dim, self.motion_dim),
        #         nn.GELU(),
        #         nn.Linear(self.motion_dim, self.motion_dim),
        #     )
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

        if self.use_motion_fusion:
            # vel_mag, acc_mag, bone_dev
            # self.motion_in_dim = 3
            
            # vel_mag, acc_mag, bone_dev, confidence [changed in 20260513]
            self.motion_in_dim = 4
            self.motion_dim = 8

            # 既存: motion feature を fusion に渡すための小さな埋め込み
            self.motion_proj = nn.Sequential(
                nn.Linear(self.motion_in_dim, self.motion_dim),
                nn.GELU(),
                nn.Linear(self.motion_dim, self.motion_dim),
            )

            # 新規: biomechanical stream
            # motion+structure raw features から独立表現を作る
            self.biomech_stream = nn.Sequential(
                nn.Linear(self.motion_in_dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )

            # 既存の2-stream fusionを3-stream fusionへ拡張
            # 入力: x_attn, x_graph, x_bio, motion_feat
            self.fusion_mlp = nn.Sequential(
                nn.Linear(dim * 3 + self.motion_dim, dim),
                nn.GELU(),
                nn.Linear(dim, 3),   # alpha, beta, gamma
            )

        elif self.use_adaptive_fusion:
            fusion_in_dim = dim * 2
            self.fusion = nn.Linear(fusion_in_dim, 2)
            self._init_fusion()

        else:
            self.motion_in_dim = 0
            self.motion_dim = 0


        # if self.use_adaptive_fusion:
        #     fusion_in_dim = dim * 2 + self.motion_dim if self.use_motion_fusion else dim * 2
        #     self.fusion = nn.Linear(fusion_in_dim, 2)
        #     self._init_fusion()

        self.last_fusion_weights = None # ===== ===== ===== [added in 20260429] ===== ===== =====


# ===== ===== ===== [added as above 20260409] ===== ===== =====


    def _init_fusion(self):
        self.fusion.weight.data.fill_(0)
        self.fusion.bias.data.fill_(0.5)

    def forward(self, x):
        """
        x: tensor with shape [B, T, J, C]
        """
        if self.hierarchical:
            B, T, J, C = x.shape
            x_attn, x_graph = x[..., :C // 2], x[..., C // 2:]

            x_attn = self.att_temporal(self.att_spatial(x_attn))
            x_graph = self.graph_temporal(self.graph_spatial(x_graph + x_attn))
        else:
            x_attn = self.att_temporal(self.att_spatial(x))
            x_graph = self.graph_temporal(self.graph_spatial(x))

        if self.hierarchical:
            x = torch.cat((x_attn, x_graph), dim=-1)

# ===== ===== ===== [added as follows 20260409] ===== ===== =====
#        elif self.use_adaptive_fusion:
#            alpha = torch.cat((x_attn, x_graph, motion_mag), dim=-1)
#            alpha = self.fusion(alpha)
#            alpha = alpha.softmax(dim=-1)
#            x = x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
        #elif self.use_adaptive_fusion:
            # if self.use_motion_fusion:
            #     #motion_mag = self._compute_motion_mag(x)
            #     #alpha_in = torch.cat((x_attn, x_graph, motion_mag), dim=-1)

            #     # motion_mag = self._compute_motion_mag(x)          # [B,T,J,1]
            #     # motion_feat = self.motion_proj(motion_mag)        # [B,T,J,motion_dim]
            #     # alpha_in = torch.cat((x_attn, x_graph, motion_feat), dim=-1)

            #     motion_feat_raw = self._compute_motion_features(x)   # if the fusion block is (Δx + acceleration), input values' size are [B,T,J,2]. if the fusion block is (v + a + bone-length deviation), input values' size are [B,T,J,3]
            #     motion_feat = self.motion_proj(motion_feat_raw)      # [B,T,J,motion_dim]
            #     alpha_in = torch.cat((x_attn, x_graph, motion_feat), dim=-1)

            # else:
            #     alpha_in = torch.cat((x_attn, x_graph), dim=-1)

            # alpha = self.fusion(alpha_in)
            # alpha = alpha.softmax(dim=-1)
            # x = x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -

        elif self.use_adaptive_fusion:
            if self.use_motion_fusion:
                # [B, T, J, 3]
                motion_feat_raw = self._compute_motion_features(x)

                # motion embedding
                motion_feat = self.motion_proj(motion_feat_raw)    # [B, T, J, motion_dim]

                # biomechanical stream
                x_bio = self.biomech_stream(motion_feat_raw)       # [B, T, J, dim]

            # ===== ===== ===== [changed in 20260516 for explicit routing] ===== ===== ===== 
                # 3-stream fusion
                # fusion_in = torch.cat([x_attn, x_graph, x_bio, motion_feat], dim=-1)
                # fusion_logits = self.fusion_mlp(fusion_in)         # [B, T, J, 3]
                # fusion_weights = torch.softmax(fusion_logits, dim=-1)

                # # save for visualization
                # self.last_fusion_weights = fusion_weights.detach()

                # alpha = fusion_weights[..., 0:1]
                # beta  = fusion_weights[..., 1:2]
                # gamma = fusion_weights[..., 2:3]

                # x = alpha * x_attn + beta * x_graph + gamma * x_bio
            # ===== ===== ===== [changed in 20260516 for explicit routing as follows] ===== ===== ===== 

                # 3-stream fusion logits
                fusion_in = torch.cat([x_attn, x_graph, x_bio, motion_feat], dim=-1)
                fusion_logits = self.fusion_mlp(fusion_in)  # [B, T, J, 3]

                # -------------------------
                # explicit motion + confidence routing
                # -------------------------
                vel_mag   = motion_feat_raw[..., 0:1]
                acc_mag   = motion_feat_raw[..., 1:2]
                bone_dev  = motion_feat_raw[..., 2:3]  # confidence-weighted bone deviation
                low_conf  = motion_feat_raw[..., 3:4]

                motion_score = vel_mag + acc_mag
                motion_score = motion_score / (motion_score.mean(dim=(1, 2), keepdim=True) + 1e-6)
                motion_score = torch.clamp(motion_score, 0.0, 3.0)

                bone_score = bone_dev / (bone_dev.mean(dim=(1, 2), keepdim=True) + 1e-6)
                bone_score = torch.clamp(bone_score, 0.0, 3.0)

                route_strength = 0.5
                conf_strength = 0.5

                alpha_logit = fusion_logits[..., 0:1] + route_strength * motion_score
                beta_logit  = fusion_logits[..., 1:2] + route_strength * (1.0 / (1.0 + motion_score))
                gamma_logit = fusion_logits[..., 2:3] + route_strength * bone_score + conf_strength * low_conf

                fusion_logits = torch.cat([alpha_logit, beta_logit, gamma_logit], dim=-1)
                fusion_weights = torch.softmax(fusion_logits, dim=-1)

                self.last_fusion_weights = fusion_weights.detach()

                alpha = fusion_weights[..., 0:1]
                beta  = fusion_weights[..., 1:2]
                gamma = fusion_weights[..., 2:3]

                x = alpha * x_attn + beta * x_graph + gamma * x_bio

            # ===== ===== ===== [changed in 20260516 for explicit routing as above] ===== ===== ===== 

            else:
                # 既存の2-stream adaptive fusion
                alpha_in = torch.cat((x_attn, x_graph), dim=-1)
                alpha = self.fusion(alpha_in)
                alpha = alpha.softmax(dim=-1)
                x = x_attn * alpha[..., 0:1] + x_graph * alpha[..., 1:2]

# ===== ===== ===== [added as avobe 20260409] ===== ===== =====

        else:
            x = (x_attn + x_graph) * 0.5

        return x

# ===== ===== ===== [added as follows 20260409] ===== ===== =====
    # def _compute_motion_mag(self, x):
    #     """
    #     x: [B, T, J, C]
    #     return: [B, T, J, 1]
    #     """
    #     vel = x[:, 1:] - x[:, :-1]              # [B, T-1, J, C]
    #     mag = torch.norm(vel, dim=-1, keepdim=True)  # [B, T-1, J, 1]
    #     pad = torch.zeros_like(mag[:, :1])      # [B, 1, J, 1]
    #     mag = torch.cat([pad, mag], dim=1)      # [B, T, J, 1]
    #     return mag

    # ===== ===== ===== [this block for Motion-aware Fusion (Δx + acceleration), changed in 20260422] ===== ===== =====
    # def _compute_motion_features(self, x):
    #     """
    #     x: [B, T, J, C]
    #     return: [B, T, J, 2]
    #         channel 0: velocity magnitude
    #         channel 1: acceleration magnitude
    #     """
    #     # velocity
    #     vel = x[:, 1:] - x[:, :-1]                          # [B, T-1, J, C]
    #     vel_mag = torch.norm(vel, dim=-1, keepdim=True)    # [B, T-1, J, 1]
    #     vel_pad = torch.zeros_like(vel_mag[:, :1])
    #     vel_mag = torch.cat([vel_pad, vel_mag], dim=1)     # [B, T, J, 1]

    #     # acceleration
    #     acc = vel[:, 1:] - vel[:, :-1]                      # [B, T-2, J, C]
    #     acc_mag = torch.norm(acc, dim=-1, keepdim=True)    # [B, T-2, J, 1]
    #     acc_pad = torch.zeros_like(vel_mag[:, :2])         # [B, 2, J, 1]
    #     acc_mag = torch.cat([acc_pad, acc_mag], dim=1)     # [B, T, J, 1]

    #     feat = torch.cat([vel_mag, acc_mag], dim=-1)       # [B, T, J, 2]
    #     return feat
    # ===== ===== ===== [this block for Motion-aware Fusion (Δx + acceleration), changed in 20260422] ===== ===== =====

    def _compute_motion_features(self, x):
        """
        x: [B, T, J, C]
        return: [B, T, J, 4]
            channel 0: velocity magnitude
            channel 1: acceleration magnitude
            channel 2: bone-length deviation
            channel 3: low-confidence score
        """
        B, T, J, C = x.shape

        coord = x[..., :2]
        conf  = x[..., 2:3]

        # -------------------------
        # 1) velocity magnitude
        # -------------------------
        #vel = x[:, 1:] - x[:, :-1]                          # [B, T-1, J, C]
        vel = coord[:, 1:] - coord[:, :-1]
        
        vel_mag = torch.norm(vel, dim=-1, keepdim=True)    # [B, T-1, J, 1]
        vel_pad = torch.zeros_like(vel_mag[:, :1])         # [B, 1, J, 1]
        vel_mag = torch.cat([vel_pad, vel_mag], dim=1)     # [B, T, J, 1]

        # -------------------------
        # 2) acceleration magnitude
        # -------------------------
        acc = vel[:, 1:] - vel[:, :-1]                      # [B, T-2, J, C]
        acc_mag = torch.norm(acc, dim=-1, keepdim=True)    # [B, T-2, J, 1]
        acc_pad = torch.zeros_like(vel_mag[:, :2])         # [B, 2, J, 1]
        acc_mag = torch.cat([acc_pad, acc_mag], dim=1)     # [B, T, J, 1]

        # -------------------------
        # 3) bone-length deviation
        # -------------------------
        bone_dev = torch.zeros(B, T, J, 1, device=x.device, dtype=x.dtype)

        for j in range(J):
            p = H36M_PARENTS[j]
            if p < 0:
                continue

            #bone_vec = x[:, :, j, :] - x[:, :, p, :]           # [B, T, C]
            bone_vec = coord[:, :, j, :] - coord[:, :, p, :]

            bone_len = torch.norm(bone_vec, dim=-1, keepdim=True)  # [B, T, 1]


            # 各サンプルの最初のフレームを基準長にする
            #bone_ref = bone_len[:, :1, :]

            # 各サンプルの時間方向の平均値を基準長にする
            #bone_ref = bone_len.mean(dim=1, keepdim=True)

            # 各サンプルの時間方向の中央値を基準長にする
            bone_ref = bone_len.median(dim=1, keepdim=True).values


            # 現在の骨長が基準長からどれだけズレているか
            dev = torch.abs(bone_len - bone_ref)               # [B, T, 1]

            bone_dev[:, :, j, :] = dev

        # [B, T, J, 3]
        # feat = torch.cat([vel_mag, acc_mag, bone_dev], dim=-1)
        # -------------------------
        # 4) low-confidence score
        # -------------------------
        conf = x[..., 2:3]

        # safety clamp
        conf = torch.clamp(conf, 0.0, 1.0)

        # low confidence -> high value
        low_conf = 1.0 - conf

        # [B,T,J,4]
        weighted_bone_dev = bone_dev * (1.0 + low_conf)
        feat = torch.cat(
            [vel_mag, acc_mag, weighted_bone_dev, low_conf],
            dim=-1
        )

        return feat

# ===== ===== ===== [added as above 20260409] ===== ===== =====


def create_layers(dim, n_layers, mlp_ratio=4., act_layer=nn.GELU, attn_drop=0., drop_rate=0., drop_path_rate=0.,
                  num_heads=8, use_layer_scale=True, qkv_bias=False, qkv_scale=None, layer_scale_init_value=1e-5,
                  use_adaptive_fusion=True, use_motion_fusion=False, use_rwkv_temporal=False, hierarchical=False, use_temporal_similarity=True,# ===== ===== ===== [added "use_motion_fusion=False" in 20260409 and "use_rwkv_temporal=False," in 20260417] ===== ===== =====
                  temporal_connection_len=1, use_tcn=False, graph_only=False, neighbour_num=4, n_frames=243):
    """
    generates MotionAGFormer layers
    """
    layers = []
    for _ in range(n_layers):
        layers.append(MotionAGFormerBlock(dim=dim,
                                          mlp_ratio=mlp_ratio,
                                          act_layer=act_layer,
                                          attn_drop=attn_drop,
                                          drop=drop_rate,
                                          drop_path=drop_path_rate,
                                          num_heads=num_heads,
                                          use_layer_scale=use_layer_scale,
                                          layer_scale_init_value=layer_scale_init_value,
                                          qkv_bias=qkv_bias,
                                          qk_scale=qkv_scale,
                                          use_adaptive_fusion=use_adaptive_fusion,
                                          use_motion_fusion=use_motion_fusion, # ===== ===== ===== [added "use_motion_fusion=False" in 20260409] ===== ===== =====
                                          use_rwkv_temporal=use_rwkv_temporal, # ===== ===== ===== [added this line in 20260417] ===== ===== =====
                                          hierarchical=hierarchical,
                                          use_temporal_similarity=use_temporal_similarity,
                                          temporal_connection_len=temporal_connection_len,
                                          use_tcn=use_tcn,
                                          graph_only=graph_only,
                                          neighbour_num=neighbour_num,
                                          n_frames=n_frames))
    layers = nn.Sequential(*layers)

    return layers


class MotionAGFormer(nn.Module):
    """
    MotionAGFormer, the main class of our model.
    """

    def __init__(self, n_layers, dim_in, dim_feat, dim_rep=512, dim_out=3, mlp_ratio=4, act_layer=nn.GELU, attn_drop=0.,
                 drop=0., drop_path=0., use_layer_scale=True, layer_scale_init_value=1e-5, use_adaptive_fusion=True, use_motion_fusion=False, use_rwkv_temporal=False,# ===== ===== ===== [added "use_motion_fusion=False" in 20260409 and "use_rwkv_temporal=False," in 20260417] ===== ===== =====
                 num_heads=4, qkv_bias=False, qkv_scale=None, hierarchical=False, num_joints=17,
                 use_temporal_similarity=True, temporal_connection_len=1, use_tcn=False, graph_only=False,
                 neighbour_num=4, n_frames=243):
        """
        :param n_layers: Number of layers.
        :param dim_in: Input dimension.
        :param dim_feat: Feature dimension.
        :param dim_rep: Motion representation dimension
        :param dim_out: output dimension. For 3D pose lifting it is set to 3
        :param mlp_ratio: MLP ratio.
        :param act_layer: Activation layer.
        :param drop: Dropout rate.
        :param drop_path: Stochastic drop probability.
        :param use_layer_scale: Whether to use layer scaling or not.
        :param layer_scale_init_value: Layer scale init value in case of using layer scaling.
        :param use_adaptive_fusion: Whether to use adaptive fusion or not.
        :param num_heads: Number of attention heads in attention branch
        :param qkv_bias: Whether to include bias in the linear layers that create query, key, and value or not.
        :param qkv_scale: scale factor to multiply after outer product of query and key. If None, it's set to
                          1 / sqrt(dim_feature // num_heads)
        :param hierarchical: Whether to use hierarchical structure or not.
        :param num_joints: Number of joints.
        :param use_temporal_similarity: If true, for temporal GCN uses top-k similarity between nodes
        :param temporal_connection_len: Connects joint to itself within next `temporal_connection_len` frames
        :param use_tcn: If true, uses MS-TCN for temporal part of the graph branch.
        :param graph_only: Uses GCN instead of GraphFormer in the graph branch.
        :param neighbour_num: Number of neighbors for temporal GCN similarity.
        :param n_frames: Number of frames. Default is 243
        """
        super().__init__()

        self.joints_embed = nn.Linear(dim_in, dim_feat)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_joints, dim_feat))
        self.norm = nn.LayerNorm(dim_feat)

        self.layers = create_layers(dim=dim_feat,
                                    n_layers=n_layers,
                                    mlp_ratio=mlp_ratio,
                                    act_layer=act_layer,
                                    attn_drop=attn_drop,
                                    drop_rate=drop,
                                    drop_path_rate=drop_path,
                                    num_heads=num_heads,
                                    use_layer_scale=use_layer_scale,
                                    qkv_bias=qkv_bias,
                                    qkv_scale=qkv_scale,
                                    layer_scale_init_value=layer_scale_init_value,
                                    use_adaptive_fusion=use_adaptive_fusion,
                                    use_motion_fusion=use_motion_fusion, # ===== ===== ===== [added "use_motion_fusion=False" in 20260409] ===== ===== =====
                                    use_rwkv_temporal=use_rwkv_temporal, # ===== ===== ===== [added this line in 20260417] ===== ===== =====
                                    hierarchical=hierarchical,
                                    use_temporal_similarity=use_temporal_similarity,
                                    temporal_connection_len=temporal_connection_len,
                                    use_tcn=use_tcn,
                                    graph_only=graph_only,
                                    neighbour_num=neighbour_num,
                                    n_frames=n_frames)

        self.rep_logit = nn.Sequential(OrderedDict([
            ('fc', nn.Linear(dim_feat, dim_rep)),
            ('act', nn.Tanh())
        ]))

        self.head = nn.Linear(dim_rep, dim_out)


    def forward(self, x, return_rep=False):
        """
        :param x: tensor with shape [B, T, J, C] (T=243, J=17, C=3)
        :param return_rep: Returns motion representation feature volume (In case of using this as backbone)
        """
        x = self.joints_embed(x)
        x = x + self.pos_embed

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        x = self.rep_logit(x)
        if return_rep:
            return x

        x = self.head(x)

        return x


def _test():
    from torchprofile import profile_macs
    import warnings
    warnings.filterwarnings('ignore')
    b, c, t, j = 1, 3, 27, 17
    random_x = torch.randn((b, t, j, c)).to('cuda')

    model = MotionAGFormer(n_layers=12, dim_in=3, dim_feat=64, mlp_ratio=4, hierarchical=False,
                           use_tcn=False, graph_only=False, n_frames=t).to('cuda')
    model.eval()

    model_params = 0
    for parameter in model.parameters():
        model_params = model_params + parameter.numel()
    print(f"Model parameter #: {model_params:,}")
    print(f"Model FLOPS #: {profile_macs(model, random_x):,}")

    # Warm-up to avoid timing fluctuations
    for _ in range(10):
        _ = model(random_x)

    import time
    num_iterations = 100 
    # Measure the inference time for 'num_iterations' iterations
    start_time = time.time()
    for _ in range(num_iterations):
        with torch.no_grad():
            _ = model(random_x)
    end_time = time.time()

    # Calculate the average inference time per iteration
    average_inference_time = (end_time - start_time) / num_iterations

    # Calculate FPS
    fps = 1.0 / average_inference_time

    print(f"FPS: {fps}")
    

    out = model(random_x)

    assert out.shape == (b, t, j, 3), f"Output shape should be {b}x{t}x{j}x3 but it is {out.shape}"


if __name__ == '__main__':
    _test()
