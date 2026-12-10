import torch
from torch import nn
from torch.nn import functional as F

class UNet(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        conditional_ch=0,
        num_lvs=4,
        base_ch=16,
        final_act="noact",
        out_ranges=None,
    ):
        super().__init__()
        self.final_act = final_act
        self.out_ranges = out_ranges
        self.out_ranges = out_ranges
        if out_ranges is not None:
            scale = [(hi - lo) if hi is not None else 1.0 for lo, hi in out_ranges]
            offset = [lo for lo, _ in out_ranges]
            self.register_buffer("out_scale", torch.tensor(scale).view(1, -1, 1, 1))
            self.register_buffer("out_offset", torch.tensor(offset).view(1, -1, 1, 1))
            self.register_buffer(
                "out_bounded",
                torch.tensor([hi is not None for _, hi in out_ranges]).view(
                    1, -1, 1, 1
                ),
            )
        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, 1, 1)

        self.down_convs = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        for lv in range(num_lvs):
            ch = base_ch * (2**lv)
            self.down_convs.append(ConvBlock2d(ch + conditional_ch, ch * 2, ch * 2))
            self.down_samples.append(nn.MaxPool2d(kernel_size=2, stride=2))
            self.up_samples.append(Upsample(ch * 4))
            self.up_convs.append(ConvBlock2d(ch * 4, ch * 2, ch * 2))
        bottleneck_ch = base_ch * (2**num_lvs)
        self.bottleneck_conv = ConvBlock2d(
            bottleneck_ch, bottleneck_ch * 2, bottleneck_ch * 2
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, 1, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(base_ch, out_ch, 3, 1, 1),
        )

    def forward(self, in_tensor, mask=None, condition=None):
        if mask is not None:
            in_tensor = in_tensor * mask

        encoded_features = []
        x = self.in_conv(in_tensor)
        for down_conv, down_sample in zip(self.down_convs, self.down_samples):
            if condition is not None:
                feature_dim = x.shape[-1]
                down_conv_out = down_conv(
                    torch.cat(
                        [x, condition.repeat(1, 1, feature_dim, feature_dim)], dim=1
                    )
                )
            else:
                down_conv_out = down_conv(x)
            x = down_sample(down_conv_out)
            encoded_features.append(down_conv_out)
        x = self.bottleneck_conv(x)
        for encoded_feature, up_conv, up_sample in zip(
            reversed(encoded_features),
            reversed(self.up_convs),
            reversed(self.up_samples),
        ):
            x = up_sample(x, encoded_feature)
            x = up_conv(x)
        x = self.out_conv(x)
        if self.out_ranges is not None:
            x = torch.where(self.out_bounded, torch.sigmoid(x), torch.relu(x))
            x = x * self.out_scale + self.out_offset
        elif self.final_act == "sigmoid":
            x = torch.sigmoid(x)
        elif self.final_act == "relu":
            x = torch.relu(x)
        elif self.final_act == "tanh":
            x = torch.tanh(x)
        else:
            x = x
        return x


class ConvBlock2d(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, 3, 1, 1),
            nn.InstanceNorm2d(mid_ch),
            nn.LeakyReLU(0.1),
            nn.Conv2d(mid_ch, out_ch, 3, 1, 1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.1),
        )

    def forward(self, in_tensor):
        return self.conv(in_tensor)


class Upsample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        out_ch = in_ch // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, 1, 1),
            nn.InstanceNorm2d(out_ch),
            nn.LeakyReLU(0.1),
        )

    def forward(self, in_tensor, encoded_feature):
        up_sampled_tensor = F.interpolate(
            in_tensor, size=None, scale_factor=2, mode="bilinear", align_corners=False
        )
        up_sampled_tensor = self.conv(up_sampled_tensor)
        return torch.cat([encoded_feature, up_sampled_tensor], dim=1)


class Patchifier(nn.Module):
    def __init__(self, in_ch, out_ch=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 64, 32, 32, 0),  # (*, in_ch, 224, 224) --> (*, 64, 7, 7)
            nn.LeakyReLU(0.1),
            nn.Conv2d(64, out_ch, 1, 1, 0),
        )

    def forward(self, x):
        return self.conv(x)


class ParameterFusionAttention(nn.Module):
    def __init__(self, num_contrasts=3, embed_dim=64, attn_dim=32):
        super().__init__()
        self.C = num_contrasts
        self.d = embed_dim
        self.d_k = attn_dim

        # Project each contrast map into embeddings
        self.encoder = nn.Conv2d(self.C, self.d, kernel_size=3, padding=1)

        # Projections for attention
        self.W_Q = nn.Linear(self.d, self.d_k)
        self.W_K = nn.Linear(self.d, self.d_k)
        self.W_V = nn.Linear(self.d, self.d_k)
        self.W_O = nn.Linear(self.d_k, self.d)

        # Final map to scalar parameter
        self.to_param = nn.Conv2d(self.d, 1, kernel_size=1)

    def forward(self, x, mask=None):
        """
        x: (B, C, H, W) - contrast-specific maps for ONE parameter (e.g. all T1 estimates)
        mask: (B, C, H, W) - 1 if contrast exists, 0 if missing
        returns: (B, 1, H, W) - fused parameter map
        """
        B, C, H, W = x.shape
        assert C == self.C, "Number of contrasts mismatch"

        # Encode contrasts jointly
        feat = self.encoder(x)  # (B, d, H, W)

        # Flatten to tokens
        feat_flat = feat.permute(0, 2, 3, 1).reshape(B * H * W, self.d)

        # Project to Q,K,V
        Q = self.W_Q(feat_flat)  # (B*H*W, d_k)
        K = self.W_K(feat_flat)
        V = self.W_V(feat_flat)

        # Expand to contrast dimension
        Qc = Q.unsqueeze(1).repeat(1, C, 1)  # (B*H*W, C, d_k)
        Kc = K.unsqueeze(1).repeat(1, C, 1)
        Vc = V.unsqueeze(1).repeat(1, C, 1)

        attn_logits = (Qc * Kc).sum(-1) / (self.d_k**0.5)  # (B*H*W, C)

        if mask is not None:
            mask_flat = mask.permute(0, 2, 3, 1).reshape(B * H * W, C)
            attn_logits = attn_logits.masked_fill(mask_flat == 0, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=1).unsqueeze(-1)  # (B*H*W, C, 1)

        # Weighted sum
        Z = (attn_weights * Vc).sum(dim=1)  # (B*H*W, d_k)
        Z = self.W_O(Z)  # (B*H*W, d)

        # Reshape back
        Z_img = Z.reshape(B, H, W, self.d).permute(0, 3, 1, 2)  # (B,d,H,W)

        # To scalar param
        param_map = self.to_param(Z_img)  # (B,1,H,W)

        # Enforce positivity
        param_map = F.softplus(param_map)
        return param_map


class UNetWithAttention(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        conditional_ch=0,
        num_lvs=4,
        base_ch=16,
        final_act="noact",
        num_params=3,
        embed_dim=64,
        attn_dim=32,
    ):
        super().__init__()
        self.UNet = UNet(in_ch, out_ch, conditional_ch, num_lvs, base_ch, final_act)
        self.Attention = ParameterFusionAttention(num_params, embed_dim, attn_dim)

    def forward(self, in_tensor, mask=None):
        # Run a single contrast through UNet
        # in_tensor: B, 1, H, W
        # mask: B, 1, H, W
        # output: B, P, H, W
        return self.UNet(in_tensor, mask)

    def fuse(self, in_tensor, mask=None):
        # Fuse multiple contrasts to parameter maps
        # list of P tensors: B, C, H, W
        # mask: B, C, H, W
        # output: B, P, H, W
        param_maps = []
        for p in range(len(in_tensor)):
            param_maps.append(self.Attention(in_tensor[p], mask))

        # Combine into single tensor
        return torch.cat(param_maps, dim=1)


class PatchClassifier(nn.Module):
    """70x70 PatchGAN as in pix2pix/CycleGAN: InstanceNorm + LeakyReLU(0.2), raw score map
    (no output sigmoid), for the least-squares GAN loss."""

    def __init__(self, in_ch, n_layers=3, num_filters=64):
        super().__init__()
        ndf, kw, padw = num_filters, 4, 1
        seq = [nn.Conv2d(in_ch, ndf, kw, stride=2, padding=padw), nn.LeakyReLU(0.2, True)]
        nf = 1
        for n in range(1, n_layers):
            prev, nf = nf, min(2 ** n, 8)
            seq += [nn.Conv2d(ndf * prev, ndf * nf, kw, stride=2, padding=padw, bias=False),
                    nn.InstanceNorm2d(ndf * nf), nn.LeakyReLU(0.2, True)]
        prev, nf = nf, min(2 ** n_layers, 8)
        seq += [nn.Conv2d(ndf * prev, ndf * nf, kw, stride=1, padding=padw, bias=False),
                nn.InstanceNorm2d(ndf * nf), nn.LeakyReLU(0.2, True)]
        seq += [nn.Conv2d(ndf * nf, 1, kw, stride=1, padding=padw)]       # raw scores
        self.model = nn.Sequential(*seq)

    def forward(self, x):
        return self.model(x)


def _groups(ch, max_groups=8):
    g = min(max_groups, ch)
    while ch % g:
        g -= 1
    return g


class FiLM(nn.Module):
    """Feature-wise affine modulation from a conditioning vector. Starts as identity."""

    def __init__(self, cond_ch, feat_ch):
        super().__init__()
        self.proj = nn.Linear(cond_ch, 2 * feat_ch)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x, cond):
        gamma, beta = self.proj(cond).chunk(2, dim=1)
        return x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]


class FiLMConvBlock(nn.Module):
    """(conv3x3 -> GroupNorm -> FiLM -> LeakyReLU) x 2."""

    def __init__(self, in_ch, out_ch, cond_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.film1 = FiLM(cond_ch, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(_groups(out_ch), out_ch)
        self.film2 = FiLM(cond_ch, out_ch)
        self.act = nn.LeakyReLU(0.1)

    def forward(self, x, cond):
        x = self.act(self.film1(self.norm1(self.conv1(x)), cond))
        x = self.act(self.film2(self.norm2(self.conv2(x)), cond))
        return x


class ContrastEncoder(nn.Module):
    """U-Net encoder with FiLM conditioning: image(s) + cond -> multi-scale features.

    In MultiContrastFusionNet it encodes one contrast (in_ch=1) conditioned on theta_c.
    """

    def __init__(self, cond_ch, base_ch=16, num_lvs=4, in_ch=1):
        super().__init__()
        self.enc_chs = [base_ch * 2 ** (i + 1) for i in range(num_lvs)]
        self.bottleneck_ch = base_ch * 2 ** (num_lvs + 1)

        self.in_conv = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.blocks = nn.ModuleList()
        in_ch = base_ch
        for ch in self.enc_chs:
            self.blocks.append(FiLMConvBlock(in_ch, ch, cond_ch))
            in_ch = ch
        self.bottleneck = FiLMConvBlock(in_ch, self.bottleneck_ch, cond_ch)

    @property
    def feature_chs(self):
        return self.enc_chs + [self.bottleneck_ch]

    def forward(self, x, cond):
        """x: [N, in_ch, H, W], cond: [N, cond_ch] -> list of [N, D_l, H_l, W_l] (skips..., bottleneck)."""
        feats = []
        x = self.in_conv(x)
        for block in self.blocks:
            x = block(x, cond)
            feats.append(x)
            x = F.max_pool2d(x, 2)
        feats.append(self.bottleneck(x, cond))
        return feats


class ParameterQueryFusion(nn.Module):
    """Per-pixel cross-attention across contrasts with one learned query per parameter.

    For each pixel, the C contrast features are the tokens. Keys/values are projected from
    z_c; the P queries are learned vectors (one per tissue parameter). Missing contrasts are
    masked out of the softmax, so the output is a convex combination of available contrasts.
    """

    def __init__(self, dim, n_params=3, n_heads=4):
        super().__init__()
        n_heads = max(1, min(n_heads, dim // 8))
        assert dim % n_heads == 0, f"dim {dim} not divisible by n_heads {n_heads}"
        self.n_params, self.n_heads, self.dim_head = n_params, n_heads, dim // n_heads
        self.scale = self.dim_head**-0.5

        self.norm = nn.LayerNorm(dim)
        self.queries = nn.Parameter(
            torch.randn(n_params, n_heads, self.dim_head) * self.scale
        )
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

    def forward(self, z, exists):
        """z: [B, C, D, H, W], exists: [B, C] bool -> z_p [B, P, D, H, W], attn [B, P, C, H, W]."""
        B, C, D, H, W = z.shape
        x = self.norm(z.permute(0, 3, 4, 1, 2))  # [B, H, W, C, D]
        k = self.to_k(x).view(B, H, W, C, self.n_heads, self.dim_head)
        v = self.to_v(x).view(B, H, W, C, self.n_heads, self.dim_head)

        logits = torch.einsum("bhwcnd,pnd->bhwpnc", k, self.queries) * self.scale
        logits = logits.masked_fill(
            ~exists[:, None, None, None, None, :], float("-inf")
        )
        attn = logits.softmax(dim=-1)  # over contrasts

        out = torch.einsum("bhwpnc,bhwcnd->bhwpnd", attn, v).reshape(
            B, H, W, self.n_params, D
        )
        out = self.to_out(out).permute(0, 3, 4, 1, 2)  # [B, P, D, H, W]
        return out, attn.mean(dim=4).permute(0, 3, 4, 1, 2)  # heads averaged


class ParameterDecoder(nn.Module):
    """U-Net decoder with FiLM conditioning: multi-scale features + cond -> out_ch maps.

    In MultiContrastFusionNet the condition is one-hot(p) (cond size n_params) and out_ch=1.
    """

    def __init__(
        self, enc_chs, bottleneck_ch, n_params=3, upsample="bilinear", out_ch=1
    ):
        super().__init__()
        self.ups = nn.ModuleList()
        self.blocks = nn.ModuleList()
        in_ch = bottleneck_ch
        for ch in reversed(enc_chs):
            if upsample == "bilinear":
                self.ups.append(
                    nn.Sequential(
                        nn.Upsample(
                            scale_factor=2, mode="bilinear", align_corners=False
                        ),
                        nn.Conv2d(in_ch, ch, 3, padding=1),
                    )
                )
            elif upsample == "transpose":
                self.ups.append(nn.ConvTranspose2d(in_ch, ch, 2, stride=2))
            else:
                raise ValueError(f"Unknown upsample method {upsample}")
            self.blocks.append(FiLMConvBlock(2 * ch, ch, n_params))
            in_ch = ch
        self.out_conv = nn.Conv2d(in_ch, out_ch, 1)

    def forward(self, feats, cond):
        """feats: list (skips..., bottleneck) of [N, D_l, H_l, W_l]; cond: [N, n_params]."""
        x = feats[-1]
        for up, block, skip in zip(self.ups, self.blocks, reversed(feats[:-1])):
            x = block(torch.cat([up(x), skip], dim=1), cond)
        return self.out_conv(x)


class MultiContrastFusionNet(nn.Module):
    def __init__(
        self,
        cond_ch=14,
        base_ch=16,
        num_lvs=4,
        n_params=3,
        n_heads=4,
        out_ranges=((0, 5), (0, 0.2), (0, None)),
        upsample="bilinear",
    ):
        super().__init__()
        self.num_lvs, self.n_params = num_lvs, n_params
        self.encoder = ContrastEncoder(cond_ch, base_ch, num_lvs)
        self.fusions = nn.ModuleList(
            [
                ParameterQueryFusion(ch, n_params, n_heads)
                for ch in self.encoder.feature_chs
            ]
        )
        self.decoder = ParameterDecoder(
            self.encoder.enc_chs,
            self.encoder.bottleneck_ch,
            n_params,
            upsample=upsample,
        )
        self.register_buffer("param_onehot", torch.eye(n_params))

        self.out_ranges = out_ranges
        if out_ranges is not None:
            assert len(out_ranges) == n_params
            scale = [(hi - lo) if hi is not None else 1.0 for lo, hi in out_ranges]
            offset = [lo for lo, _ in out_ranges]
            self.register_buffer("out_scale", torch.tensor(scale).view(1, -1, 1, 1))
            self.register_buffer("out_offset", torch.tensor(offset).view(1, -1, 1, 1))
            self.register_buffer(
                "out_bounded",
                torch.tensor([hi is not None for _, hi in out_ranges]).view(
                    1, -1, 1, 1
                ),
            )

    def encode(self, images, mask, conditions):
        """Shared encoder over all contrasts -> list of [B, C, D_l, H_l, W_l] (z_c at each level)."""
        B, C, H, W = images.shape
        assert (
            H % 2**self.num_lvs == 0 and W % 2**self.num_lvs == 0
        ), "H, W must divide 2**num_lvs"
        x = (images * mask).reshape(B * C, 1, H, W)
        feats = self.encoder(x, conditions.reshape(B * C, -1))
        return [f.view(B, C, *f.shape[1:]) for f in feats]

    def fuse(self, z_c, exists):
        """Fuse each level across contrasts -> list of [B, P, D_l, H_l, W_l] (z_p), attention maps."""
        exists = exists.bool()
        none_left = ~exists.any(dim=1)
        if (
            none_left.any()
        ):  # avoid NaN softmax; these samples should be excluded from losses
            exists = exists.clone()
            exists[none_left, 0] = True
        fused, attns = zip(*(fusion(z, exists) for fusion, z in zip(self.fusions, z_c)))
        return list(fused), list(attns)

    def decode(self, z_p):
        """Shared decoder over parameters -> [B, P, H, W] (before range mapping)."""
        B, P = z_p[0].shape[:2]
        feats = [z.reshape(B * P, *z.shape[2:]) for z in z_p]
        cond = self.param_onehot.repeat(B, 1)  # [B*P, P], p fastest
        return self.decoder(feats, cond).view(B, P, *feats[0].shape[-2:])

    def forward(self, images, mask, conditions, exists, return_attention=False):
        z_c = self.encode(images, mask, conditions)
        z_p, attns = self.fuse(z_c, exists)
        x = self.decode(z_p)
        if self.out_ranges is not None:
            x = torch.where(self.out_bounded, torch.sigmoid(x), F.softplus(x))
            x = x * self.out_scale + self.out_offset
        x = x * mask
        return (x, attns) if return_attention else x


class FiLMUNet(nn.Module):
    """U-Net with FiLM conditioning in every encoder and decoder block.

    Same building blocks as MultiContrastFusionNet (ContrastEncoder + ParameterDecoder),
    without the attention fusion: one multi-channel input, one conditioning vector. Used as
    the CycleGAN F (T1/T2/PD + theta -> weighted image), where the acquisition must shape the
    decoder, not only the encoder. The call signature matches UNet:
    forward(x, mask=None, condition=None) with condition [B, C] or [B, C, 1, 1].
    """

    def __init__(
        self,
        in_ch,
        out_ch,
        conditional_ch=14,
        base_ch=16,
        num_lvs=4,
        final_act="relu",
        upsample="bilinear",
    ):
        super().__init__()
        assert final_act in ("relu", "softplus", "sigmoid", "noact"), final_act
        self.num_lvs, self.cond_ch, self.final_act = num_lvs, conditional_ch, final_act
        self.encoder = ContrastEncoder(conditional_ch, base_ch, num_lvs, in_ch=in_ch)
        self.decoder = ParameterDecoder(
            self.encoder.enc_chs,
            self.encoder.bottleneck_ch,
            conditional_ch,
            upsample=upsample,
            out_ch=out_ch,
        )

    def forward(self, x, mask=None, condition=None):
        B, _, H, W = x.shape
        assert (
            H % 2**self.num_lvs == 0 and W % 2**self.num_lvs == 0
        ), "H, W must divide 2**num_lvs"
        if mask is not None:
            x = x * mask
        cond = (
            condition.reshape(B, -1)
            if condition is not None
            else x.new_zeros(B, self.cond_ch)
        )
        x = self.decoder(self.encoder(x, cond), cond)
        if self.final_act == "relu":
            x = torch.relu(x)
        elif self.final_act == "softplus":
            x = F.softplus(x)
        elif self.final_act == "sigmoid":
            x = torch.sigmoid(x)
        return x


class ThetaEncoder(nn.Module):
    """Image -> contrast code θ ∈ R^theta_dim (global, so it cannot carry spatial anatomy).

    Strided conv stack, then average pooling over the brain mask (background excluded),
    then a linear head.
    """

    def __init__(self, theta_dim=2, base_ch=16, num_lvs=4, in_ch=1):
        super().__init__()
        layers, ch = [], in_ch
        for i in range(num_lvs):
            out = base_ch * 2**i
            layers += [
                nn.Conv2d(ch, out, 3, padding=1),
                nn.GroupNorm(_groups(out), out),
                nn.LeakyReLU(0.1),
                nn.Conv2d(out, out, 3, stride=2, padding=1),
                nn.GroupNorm(_groups(out), out),
                nn.LeakyReLU(0.1),
            ]
            ch = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(ch, theta_dim)

    def forward(self, x, mask=None):
        """x: [B, 1, H, W], mask: [B, 1, H, W] -> θ [B, theta_dim]."""
        if mask is not None:
            x = x * mask
        f = self.features(x)
        if mask is None:
            pooled = f.mean(dim=(2, 3))
        else:
            w = F.interpolate(mask.float(), size=f.shape[-2:], mode="area")
            pooled = (f * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp_min(1e-6)
        return self.head(pooled)


class HACA3FusionNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_ch, 8, 3, 1, 1),
            nn.InstanceNorm3d(8),
            nn.LeakyReLU(),
            nn.Conv3d(8, 16, 3, 1, 1),
            nn.InstanceNorm3d(16),
            nn.LeakyReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv3d(in_ch + 16, 16, 3, 1, 1),
            # nn.InstanceNorm3d(16),
            nn.LeakyReLU(),
            nn.Conv3d(16, out_ch, 3, 1, 1),
            nn.ReLU(),
        )

    def forward(self, x):
        # return self.conv2(x + self.conv1(x))
        return self.conv2(torch.cat([x, self.conv1(x)], dim=1))

class ConcatFusion(nn.Module):
    """Fixed-input replacement for ParameterQueryFusion (no attention).

    Concatenates the features of the C contrasts and maps them to P per-parameter features
    with a learned 1x1 convolution: [B, C, D, H, W] -> [B, P, D, H, W], the same shape the
    attention fusion produces. Withheld contrasts (exists = False) are zeroed, so held-out
    training still works, but the number and order of inputs are fixed.
    """

    def __init__(self, ch, n_contrasts, n_params):
        super().__init__()
        self.n_contrasts, self.n_params = n_contrasts, n_params
        self.proj = nn.Conv2d(n_contrasts * ch, n_params * ch, kernel_size=1)

    def forward(self, z, exists):
        B, C, D, H, W = z.shape
        assert C == self.n_contrasts, f"expected {self.n_contrasts} contrasts, got {C}"
        z = z * exists[:, :, None, None, None].to(z.dtype)
        return self.proj(z.reshape(B, C * D, H, W)).view(B, self.n_params, D, H, W), None


class FixedInputFusionNet(MultiContrastFusionNet):
    """MultiContrastFusionNet with the attention fusion replaced by ConcatFusion.

    Same shared per-contrast encoder (FiLM-conditioned), same per-parameter decoder and output
    ranges, same forward(images, mask, conditions, exists) call; only the cross-contrast
    fusion differs, so it is a direct ablation of the attention mechanism. Inputs must always
    be the n_contrasts contrasts in the config's `contrasts` order.
    """

    def __init__(
        self,
        n_contrasts,
        cond_ch=14,
        base_ch=16,
        num_lvs=4,
        n_params=3,
        out_ranges=((0, 5), (0, 0.2), (0, None)),
        upsample="bilinear",
        n_heads=1,  # accepted so the fusion YAML options can be reused; unused
    ):
        super().__init__(cond_ch, base_ch, num_lvs, n_params, 1, out_ranges, upsample)
        self.n_contrasts = n_contrasts
        self.fusions = nn.ModuleList(
            [ConcatFusion(ch, n_contrasts, n_params) for ch in self.encoder.feature_chs]
        )