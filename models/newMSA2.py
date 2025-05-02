# Swin Transfromer
# https://arxiv.org/abs/2103.14030

import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import DropPath, to_2tuple, trunc_normal_

class WindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.
    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.mv = nn.Linear(dim, dim * 3, bias=qkv_bias)  # dim = 64
        # self.minusSoftmax = minusSigmoid()
        self.sigmoid2 = Sigmoid2()

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.one = nn.Conv2d(num_heads, num_heads, kernel_size=1, groups=num_heads)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)  # N:window-size * windows-size
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        # print("x-shape", x.shape)
        # print("number of heads", self.num_heads)
        B_, N, C = x.shape
        mv = self.mv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4) # qkv(x): 16,64,64*3
        # qkv = 3,16,2,64,32
        # print("qkvt", qkvt.shape)
        m, k, v = mv[0], mv[1], mv[2]  # make torchscript happy (cannot use tensor as tuple) # m:16,2,64,32
        k = k * self.scale
        m1 = m.float().repeat_interleave(N, dim = 3)          # 16,2,64,2048  t矩阵每一列复制N倍
        m2 = m.float().transpose(-2, -1).reshape(B_, self.num_heads, 1, N*(C//self.num_heads))  # 16,2,1,2048  t矩阵转置并沿行拼接
        m2 = torch.abs(m2).repeat_interleave(N, dim=2)   #　16,2,64,2048   # t2矩阵复制N行
        m3 = torch.abs((m1-m2)).reshape(B_, self.num_heads, N, C//self.num_heads, N).permute(0, 1, 3, 2, 4)  # 16,2,32,64,64  # 两矩阵相减

        # k0 = k.float().transpose(-2, -1).reshape(B_, self.num_heads, 1, N * (C // self.num_heads))
        # k0 = torch.abs(k0).repeat_interleave(N, dim=2)  # 16,2,64,2048   # t2矩阵复制N行
        # k0 = k0.reshape(B_, self.num_heads, N, C // self.num_heads, N).permute(0, 1, 3, 2, 4)  # 分母
        # k0 = torch.sum(k0, 2)  # 16,2,64,64   矩阵相减后相加 得到 分母

        m0 = m2.reshape(B_, self.num_heads, N, C//self.num_heads, N).permute(0, 1, 3, 2, 4)  # 分母
        m0 = torch.sum(m0, 2)  # 16,2,64,64   矩阵相减后相加 得到 分母
        #
        m3 = m3.reshape(B_, self.num_heads, N, C // self.num_heads, N).permute(0, 1, 3, 2, 4)
        m3 = torch.sum(m3, 2)  # 分子

        m5 = m3 / m0
        m5 = self.one(m5)  # 16,2,64,64

        attn = self.sigmoid2(m5)

        # h, c, l, w = attn.shape
        # b = attn.clone()
        # diag = b[0][0]
        # diag[diag > -1000] = 1
        # diag[torch.eye(l, dtype=torch.bool)] = 0
        # attn = attn*diag
        # print('m5', m5.shape)
        attn = self.softmax(attn)

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww  　2,64,64
        # print('bias', relative_position_bias.shape)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        else:
            attn = attn

        attn = self.attn_drop(attn)

        # print(attn.dtype, v.dtype)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)  # 16,64,64  # attn@v = 16,2,64,32
        # print("x", (attn@v).shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class SelfDefinedSigmoid2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        result = torch.sub(2, torch.divide(2*torch.tensor(1), (1 + torch.exp(-inp))))
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        # ctx.saved_tensors is tuple (tensors, grad_fn)
        result, = ctx.saved_tensors
        return grad_output * (-2) * result * (1 - result)


class Sigmoid2(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        out = SelfDefinedSigmoid2.apply(x)
        return out

class minusSigmoid(nn.Module):
    def __init__(self):
        super(minusSigmoid, self).__init__()
        self.sigmoid = nn.Sigmoid()
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        x = 1 - self.sigmoid(x)
        return x

class ECA(nn.Module):
    """Constructs a ECA module.
    Args:
        channel: Number of channels of the input feature map
        k_size: Adaptive selection of kernel size
    """
    def __init__(self, c1, k_size=3):
        super(ECA, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # print("x", x.shape)
        # feature descriptor on the global spatial information
        y = self.avg_pool(x)

        # Two different branches of ECA module  [1, 64, 1, 1]->[1,64,1]->[1,1,64]->  -> [1, 64, 1, 1]
        y = self.conv(y.squeeze(-1).transpose(-1, -2)).transpose(-1, -2).unsqueeze(-1)

        # Multi-scale information fusion
        y = self.sigmoid(y)
        # x = x * y.expand_as(x)

        return y

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

def window_partition(x, window_size):
    """
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    assert H % window_size == 0, 'feature map h and w can not divide by window size'
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)  # 1,4,8,4,8,64
    # print("x-window", x.shape)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows

def window_reverse(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image
    Returns:
        x: (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x

class SwinTransformerLayer(nn.Module):
    r""" Swin Transformer Layer.
    Args:
        dim (int): Number of input channels.
        input_resolution (tuple[int]): Input resulotion.
        num_heads (int): Number of attention heads.
        window_size (int): Window size.
        shift_size (int): Shift size for SW-MSA.
        mlp_ratio (float): Ratio of mlp hidden dim to embedding dim.  mlp_ratio=4 输入维度扩大4倍
        qkv_bias (bool, optional): If True, add a learnable bias to query, key, value. Default: True
        qk_scale (float | None, optional): Override default qk scale of head_dim ** -0.5 if set.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float, optional): Stochastic depth rate. Default: 0.0
        act_layer (nn.Module, optional): Activation layer. Default: nn.GELU
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, dim, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        # if min(self.input_resolution) <= self.window_size:
        #     # if window size is larger than input resolution, we don't partition windows
        #     self.shift_size = 0
        #     self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.eca = ECA(dim)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def create_mask(self, H, W):
        # calculate attention mask for SW-MSA
        img_mask = torch.zeros((1, H, W, 1))  # 1 H W 1
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        return attn_mask

    def forward(self, x):
        # reshape x[b c h w] to x[b l c]
        _, _, H_, W_ = x.shape  # 1,64,32,32
        # print("X-shape-STr", x.shape)
        # print("window-size", self.window_size)
        # 判断patch size是不是window size整数倍 若不是则需要padding  # window-size = 8
        Padding = False
        if min(H_, W_) < self.window_size or H_ % self.window_size != 0:
            Padding = True
            # print(f'img_size {min(H_, W_)} is less than (or not divided by) window_size {self.window_size}, Padding.')
            pad_r = (self.window_size - W_ % self.window_size) % self.window_size
            pad_b = (self.window_size - H_ % self.window_size) % self.window_size
            # ( W_left, W_right, H_top, H_bottom, C_front, C_back)
            # 这里在原图右和下padding
            x = F.pad(x, (0, pad_r, 0, pad_b))
        # print('2', x.shape)
        # [B, C, H, W]->[B, C, HW]->[B, HW, C]   [1, 64, 32, 32]->[1, 64, 1024]->[1, 1024, 64]
        B, C, H, W = x.shape
        y = self.eca(x)
        y = y.permute(0, 2, 3, 1)
        L = H * W  # 64
        x = x.permute(0, 2, 3, 1).contiguous().view(B, L, C)  # b, L, c
        # print("x-reshape", x.shape)
        # create mask from init to forward
        if self.shift_size > 0:
            attn_mask = self.create_mask(H, W).to(x.device)
        else:
            attn_mask = None

        shortcut = x
        # print("x", x.shape)
        x = self.norm1(x)
        x = x.view(B, H, W, C)  # 1,32,32,64
        # print("x-norm", x.shape)
        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # partition windows 分割窗口
        x_windows = window_partition(shifted_x,
                                     self.window_size)  # number of Windows*B, window_size, window_size, C #16,8,8,64
        x_windows = x_windows.view(-1, self.window_size * self.window_size,
                                   C)  # nW*B, window_size*window_size, C # 16,64,64
        # print("x_windows", x_windows.shape)
        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask)  # nW*B, window_size*window_size, C

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # B H' W' C

        shifted_x = shifted_x * y.expand_as(x)

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        x = x.permute(0, 2, 1).contiguous().view(-1, C, H, W)  # b c h w

        if Padding:
            x = x[:, :, :H_, :W_]  # reverse padding
        return x