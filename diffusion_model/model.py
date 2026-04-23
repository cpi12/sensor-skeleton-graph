import torch
from torch import nn
import torch.nn.functional as F
import math

from .graph_modules import (
    build_bone_attn_mask,
    build_adjacency_matrix,
    BONE_EDGES_16,
    NUM_JOINTS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Time + class embedding
# ─────────────────────────────────────────────────────────────────────────────

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        x = x.float()
        half = self.dim // 2
        emb = math.log(10000.0) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

class SpatialConvBlock(nn.Module):
    """Conv1D + time/class emb + BN + GELU. Per-frame spatial filter over joint-features."""
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.time_proj = nn.Linear(time_emb_dim, out_ch)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm1d(out_ch)
        self.act = nn.GELU()

    def forward(self, x, time_emb):
        t = self.time_proj(time_emb).unsqueeze(-1)
        return self.act(self.bn(self.conv(x) + t))


class TemporalBiLSTM(nn.Module):
    def __init__(self, in_dim, out_dim, num_layers=1):
        super().__init__()
        assert out_dim % 2 == 0, "out_dim must be even for bidirectional LSTM"
        self.lstm = nn.LSTM(
            in_dim, out_dim // 2, num_layers=num_layers,
            batch_first=True, bidirectional=True,
        )

    def forward(self, x):
        # x: (B, C, L) → (B, L, C)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        return x.permute(0, 2, 1)


class Downsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.deconv = nn.ConvTranspose1d(in_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x):
        return self.deconv(x)


class GraphAttentionBottleneck(nn.Module):
    def __init__(self, channels, context_dim, time_emb_dim,
                 num_heads=4, dropout=0.1, num_joints=NUM_JOINTS):
        super().__init__()
        self.channels = channels          # per-joint feature dim
        self.num_joints = num_joints

        assert channels % num_heads == 0, \
            f"channels ({channels}) must be divisible by num_heads ({num_heads})"

        # ── Graph convolution with learnable edge weights ────────────────────
        A = build_adjacency_matrix(num_joints, BONE_EDGES_16,
                                   include_self=True, device="cpu")
        self.register_buffer("A_hat", A, persistent=False)
        self.edge_weights = nn.Parameter(torch.zeros(num_joints, num_joints))

        self.gc_linear = nn.Linear(channels, channels)
        self.gc_norm = nn.LayerNorm(channels)

        # ── Self-attention over joints (bone-masked) ─────────────────────────
        self.attn_norm = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True,
        )
        self.ff_norm = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels * 2, channels),
        )

        # ── Cross-attention to sensor context ────────────────────────────────
        self.n_ctx_tokens = 4
        self.ctx_to_tokens = nn.Linear(context_dim, channels * self.n_ctx_tokens)
        self.cross_norm_q = nn.LayerNorm(channels)
        self.cross_norm_kv = nn.LayerNorm(channels)
        self.cross_attn = nn.MultiheadAttention(
            channels, num_heads, dropout=dropout, batch_first=True,
        )

        # ── FiLM conditioning from (time + sensor context) ───────────────────
        self.film_proj = nn.Sequential(
            nn.Linear(time_emb_dim + context_dim, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels * 2),
        )

        # ── Output: zero-init so block starts as identity ─────────────────────
        self.out_linear = nn.Linear(channels, channels)
        nn.init.zeros_(self.out_linear.weight)
        nn.init.zeros_(self.out_linear.bias)

        # 2-hop bone mask
        self.register_buffer(
            "spatial_attn_mask",
            build_bone_attn_mask(num_joints, BONE_EDGES_16,
                                 device="cpu", hops=2, include_self=True),
            persistent=False,
        )

    def forward(self, x, time_emb, context):
        """
        x:       (B, C, 16)  — 16 joints, each with C features
        time_emb:(B, time_emb_dim)
        context: (B, context_dim)
        """
        B, C, N = x.shape
        assert N == self.num_joints, f"Expected {self.num_joints} joints, got {N}"
        assert C == self.channels, f"Expected {self.channels} channels, got {C}"

        # (B, C, 16) → (B, 16, C) so attention is over joints
        h = x.permute(0, 2, 1)                               # (B, 16, C)
        residual = h

        # ── 1. Graph conv over joints ────────────────────────────────────────
        A = self.A_hat + self.edge_weights
        h_gc = torch.einsum("nm,bmc->bnc", A, h)             # (B, 16, C)
        h_gc = self.gc_norm(self.gc_linear(h_gc))
        h = h + F.gelu(h_gc)

        # ── 2. Bone-masked self-attention over joints ────────────────────────
        attn_in = self.attn_norm(h)
        attn_out, _ = self.attn(
            attn_in, attn_in, attn_in,
            attn_mask=self.spatial_attn_mask,
            need_weights=False,
        )
        h = h + attn_out
        h = h + self.ff(self.ff_norm(h))

        # ── 3. Cross-attention to sensor context ─────────────────────────────
        kv = self.ctx_to_tokens(context).view(B, self.n_ctx_tokens, self.channels)
        kv = self.cross_norm_kv(kv)
        q = self.cross_norm_q(h)
        cross_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        h = h + cross_out

        # ── 4. FiLM from (time + context) ────────────────────────────────────
        film_in = torch.cat([time_emb, context], dim=-1)
        film = self.film_proj(film_in)                       # (B, 2*C)
        gamma, beta = film.chunk(2, dim=-1)                  # (B, C) each
        gamma = gamma.unsqueeze(1)                           # (B, 1, C)
        beta = beta.unsqueeze(1)
        h = h * (1.0 + torch.tanh(gamma)) + beta

        # ── 5. Output (zero-init → starts as residual pass-through) ──────────
        delta = self.out_linear(h)
        h = residual + delta

        # (B, 16, C) → (B, C, 16)
        return h.permute(0, 2, 1)


class HybridDenoiser(nn.Module):
    def __init__(
        self,
        skeleton_dim=32,       # window_size
        time_emb_dim=128,      # matches MDM standard
        context_dim=256,       # sensor outputs hidden*2=256
        hidden_dim=128,        # base channel count for UNet
        num_classes=12,
    ):
        super().__init__()
        self.skeleton_dim = skeleton_dim

        # ── Time + class embedding ──────────────────────────────────────────
        # +1 class for CFG null class
        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        self.num_classes = num_classes

        # Input projection: (B, T, 48) → (B, hidden_dim, 48)
        # Note: T is the CHANNEL dimension for Conv1d (skeleton_dim semantic)
        self.input_proj = nn.Conv1d(skeleton_dim, hidden_dim, kernel_size=1)

        # ── Encoder ──────────────────────────────────────────────────────────
        # Stage 1: (hidden_dim, 48) → (hidden_dim*2, 48)
        self.enc_temp_1 = TemporalBiLSTM(hidden_dim, hidden_dim * 2)
        self.enc_spat_1 = SpatialConvBlock(hidden_dim * 2, hidden_dim * 2, time_emb_dim)
        # Downsample: 48 → 24 (feature dim) NOT time axis! Channel increase
        self.enc_down_1 = Downsample(hidden_dim * 2, hidden_dim * 4)

        # Stage 2: (hidden_dim*4, 24) → (hidden_dim*4, 24)
        self.enc_temp_2 = TemporalBiLSTM(hidden_dim * 4, hidden_dim * 4)
        self.enc_spat_2 = SpatialConvBlock(hidden_dim * 4, hidden_dim * 4, time_emb_dim)
        self.enc_down_2 = Downsample(hidden_dim * 4, hidden_dim * 8)

        # Stage 3: (hidden_dim*8, 12)
        self.enc_temp_3 = TemporalBiLSTM(hidden_dim * 8, hidden_dim * 8)
        self.enc_spat_3 = SpatialConvBlock(hidden_dim * 8, hidden_dim * 8, time_emb_dim)
        self.L_in_bottleneck = 12
        self.graph_num_joints = NUM_JOINTS     # 16
        self.graph_channels = 128              # per-joint feature dim inside graph

        # Project L: (B, C, 12) → (B, C, 16)
        self.bottleneck_L_in = nn.Linear(self.L_in_bottleneck, self.graph_num_joints)
        # Project C: (B, 1024, 16) → (B, 128, 16)
        self.bottleneck_C_in = nn.Conv1d(hidden_dim * 8, self.graph_channels, kernel_size=1)

        self.graph_bottleneck = GraphAttentionBottleneck(
            channels=self.graph_channels,
            context_dim=context_dim,
            time_emb_dim=time_emb_dim,
            num_heads=4,
            dropout=0.1,
            num_joints=NUM_JOINTS,
        )

        # Project C back: (B, 128, 16) → (B, 1024, 16)
        self.bottleneck_C_out = nn.Conv1d(self.graph_channels, hidden_dim * 8, kernel_size=1)
        # Project L back: (B, 1024, 16) → (B, 1024, 12)
        self.bottleneck_L_out = nn.Linear(self.graph_num_joints, self.L_in_bottleneck)
        # Zero-init the final L_out projection so the whole graph branch starts as identity
        nn.init.zeros_(self.bottleneck_L_out.weight)
        nn.init.zeros_(self.bottleneck_L_out.bias)

        # ── Decoder with skip connections ────────────────────────────────────
        # Stage 1: (hidden_dim*8, 12) → (hidden_dim*4, 24) via upsample, concat skip2
        self.dec_up_1 = Upsample(hidden_dim * 8, hidden_dim * 4)
        # After concat with skip from enc stage 2 (hidden_dim*4), channels = hidden_dim*8
        self.dec_temp_1 = TemporalBiLSTM(hidden_dim * 8, hidden_dim * 4)
        self.dec_spat_1 = SpatialConvBlock(hidden_dim * 4, hidden_dim * 4, time_emb_dim)

        # Stage 2: (hidden_dim*4, 24) → (hidden_dim*2, 48) via upsample, concat skip1
        self.dec_up_2 = Upsample(hidden_dim * 4, hidden_dim * 2)
        # After concat with skip from enc stage 1 (hidden_dim*2), channels = hidden_dim*4
        self.dec_temp_2 = TemporalBiLSTM(hidden_dim * 4, hidden_dim * 2)
        self.dec_spat_2 = SpatialConvBlock(hidden_dim * 2, hidden_dim, time_emb_dim)

        # Output projection: (B, hidden_dim, 48) → (B, skeleton_dim, 48)
        self.output_proj = nn.Conv1d(hidden_dim, skeleton_dim, kernel_size=1)

    def forward(self, x, context, time, sensor_pred):
        """
        x:           (B, T, 48)
        context:     (B, 256)
        time:        (B,)
        sensor_pred: (B,)  — labels in [0, num_classes], num_classes == null
        """
        device = x.device
        context = context.to(device)
        time = time.to(device)
        sensor_pred = sensor_pred.to(device)

        # Clamp labels to valid range (handles CFG null class)
        sensor_pred = sensor_pred.clamp(max=self.num_classes)

        # Time + class embedding
        t_emb = self.time_mlp(time)
        c_emb = self.class_emb(sensor_pred)
        tc_emb = t_emb + c_emb                     # (B, time_emb_dim)

        # Input projection
        h = self.input_proj(x)                      # (B, hidden, 48)

        # Encoder stage 1
        h = self.enc_temp_1(h)
        h = self.enc_spat_1(h, tc_emb)
        skip1 = h                                   # (B, hidden*2, 48)
        h = self.enc_down_1(h)                      # (B, hidden*4, 24)

        # Encoder stage 2
        h = self.enc_temp_2(h)
        h = self.enc_spat_2(h, tc_emb)
        skip2 = h                                   # (B, hidden*4, 24)
        h = self.enc_down_2(h)                      # (B, hidden*8, 12)

        # Encoder stage 3 (bottleneck entry)
        h = self.enc_temp_3(h)
        h = self.enc_spat_3(h, tc_emb)              # (B, hidden*8, 12)

        # ── Graph bottleneck ─────────────────────────────────────────────────
        # h shape here: (B, 1024, 12)
        h_skip = h                                         # residual around graph block
        h_g = self.bottleneck_L_in(h)                      # (B, 1024, 16)
        h_g = self.bottleneck_C_in(h_g)                    # (B, 128, 16)
        h_g = self.graph_bottleneck(h_g, tc_emb, context)  # (B, 128, 16)
        h_g = self.bottleneck_C_out(h_g)                   # (B, 1024, 16)
        h_g = self.bottleneck_L_out(h_g)                   # (B, 1024, 12) — zero-init
        h = h_skip + h_g                                   # residual

        # Decoder stage 1
        h = self.dec_up_1(h)                        # (B, hidden*4, 24)
        h = torch.cat([h, skip2], dim=1)            # (B, hidden*8, 24)
        h = self.dec_temp_1(h)
        h = self.dec_spat_1(h, tc_emb)              # (B, hidden*4, 24)

        # Decoder stage 2
        h = self.dec_up_2(h)                        # (B, hidden*2, 48)
        h = torch.cat([h, skip1], dim=1)            # (B, hidden*4, 48)
        h = self.dec_temp_2(h)
        h = self.dec_spat_2(h, tc_emb)              # (B, hidden, 48)

        return self.output_proj(h)                  # (B, skeleton_dim=T, 48)



class Diffusion1D(nn.Module):
    def __init__(self, skeleton_dim=32, num_classes=12):
        super().__init__()
        self.denoiser = HybridDenoiser(
            skeleton_dim=skeleton_dim,
            time_emb_dim=128,
            context_dim=256,
            hidden_dim=128,
            num_classes=num_classes,
        )
        self.num_classes = num_classes

        # Initialize linear/conv layers (but respect zero-init output layers)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, (nn.Conv1d, nn.ConvTranspose1d)):
            if not torch.all(m.weight == 0):
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None and not torch.all(m.bias == 0):
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Linear):
            if not torch.all(m.weight == 0):
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None and not torch.all(m.bias == 0):
                nn.init.zeros_(m.bias)

    def forward(self, x, context, time, sensor_pred):
        return self.denoiser(x, context, time, sensor_pred)


BoneAttentionDenoiser = HybridDenoiser
