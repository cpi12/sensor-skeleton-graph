"""
graph_modules.py

16-joint layout:
   0=Pelvis      1=SpineNavel   2=Neck
   3=ShoulderL   4=ElbowL       5=WristL
   6=ShoulderR   7=ElbowR       8=WristR
   9=HipL       10=KneeL       11=AnkleL      12=FootL
  13=HipR       14=KneeR       15=AnkleR
"""

import math
import torch
from torch import nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Skeleton adjacency
# ─────────────────────────────────────────────────────────────────────────────

BONE_EDGES_16 = [
    # Spine
    (0, 1), (1, 2),
    # Left arm
    (2, 3), (3, 4), (4, 5),
    # Right arm
    (2, 6), (6, 7), (7, 8),
    # Left leg
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Right leg
    (0, 13), (13, 14), (14, 15),
]
NUM_JOINTS = 16


def build_adjacency_matrix(num_nodes=16, edges=None, include_self=True, device="cpu"):
    if edges is None:
        edges = BONE_EDGES_16

    A = torch.zeros(num_nodes, num_nodes, device=device)
    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0

    if include_self:
        A = A + torch.eye(num_nodes, device=device)

    D = A.sum(dim=1)
    D_inv_sqrt = torch.pow(D.clamp(min=1e-6), -0.5)
    D_mat = torch.diag(D_inv_sqrt)
    A_norm = D_mat @ A @ D_mat
    return A_norm


def build_bone_attn_mask(num_nodes=16, edges=None, device="cpu", hops=2, include_self=True):
    """
    Additive attention mask restricting each joint to k-hop bone neighbours.
    hops=2 allows parent, child, grandparent/grandchild access; balanced choice.
    """
    if hops == 0:
        return None
    if edges is None:
        edges = BONE_EDGES_16

    adj = torch.zeros(num_nodes, num_nodes, dtype=torch.bool, device=device)
    for i, j in edges:
        adj[i, j] = True
        adj[j, i] = True
    if include_self:
        adj.fill_diagonal_(True)

    if hops > 1:
        reach = adj.clone()
        cur = adj.float()
        base = adj.float()
        for _ in range(hops - 1):
            cur = (cur @ base > 0).float()
            reach = reach | cur.bool()
        adj = reach

    mask = torch.zeros(num_nodes, num_nodes, device=device)
    mask[~adj] = float("-inf")
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Sinusoidal embedding for diffusion timesteps
# ─────────────────────────────────────────────────────────────────────────────

class SinusoidalPositionEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        x = x.float()
        half_dim = self.dim // 2
        emb = math.log(10000.0) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return emb


# ─────────────────────────────────────────────────────────────────────────────
# Graph Convolution layer
# ─────────────────────────────────────────────────────────────────────────────

class GraphConv(nn.Module):
    """H' = sigma((A_hat + M) H W), M learnable (init zero)."""
    def __init__(self, in_dim, out_dim, num_nodes=16, edges=None,
                 dropout=0.1, learnable_edges=True):
        super().__init__()
        A = build_adjacency_matrix(num_nodes, edges, include_self=True, device="cpu")
        self.register_buffer("A_hat", A, persistent=False)

        if learnable_edges:
            self.edge_weights = nn.Parameter(torch.zeros(num_nodes, num_nodes))
        else:
            self.register_parameter("edge_weights", None)

        self.linear = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """x: (B, N, F_in)"""
        A = self.A_hat + self.edge_weights if self.edge_weights is not None else self.A_hat
        h = torch.einsum("nm,bmf->bnf", A, x)
        h = self.linear(h)
        h = F.gelu(h)
        h = self.norm(h)
        h = self.dropout(h)
        return h


# ─────────────────────────────────────────────────────────────────────────────
# Spatial / Temporal / Cross attention blocks
# ─────────────────────────────────────────────────────────────────────────────

class SpatialAttnBlock(nn.Module):
    def __init__(self, d_model, num_heads=4, dropout=0.1, num_nodes=16):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class TemporalAttnBlock(nn.Module):
    """Self-attention over T frames per joint."""
    def __init__(self, d_model, num_heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class CrossAttnBlock(nn.Module):
    """Cross-attention: joint queries ← sensor context keys/values."""
    def __init__(self, d_model, context_dim, num_heads=4, dropout=0.1, context_tokens=8):
        super().__init__()
        self.context_tokens = context_tokens
        self.ctx_proj = nn.Linear(context_dim, d_model * context_tokens)
        self.attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 2, d_model),
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, context):
        B = x.size(0)
        kv = self.ctx_proj(context).view(B, self.context_tokens, -1)
        kv = self.norm_kv(kv)
        q = self.norm_q(x)
        attn_out, _ = self.attn(q, kv, kv, need_weights=False)
        x = x + self.drop(attn_out)
        x = x + self.drop(self.ff(self.norm_out(x)))
        return x


class STGraphBlock(nn.Module):
    """GraphConv → Spatial attention → [FiLM] → Temporal attention."""
    def __init__(self, d_model, num_heads=4, dropout=0.1,
                 num_nodes=16, edges=None, use_graph_conv=True):
        super().__init__()
        self.use_graph_conv = use_graph_conv
        if use_graph_conv:
            self.graph_conv = GraphConv(d_model, d_model, num_nodes=num_nodes,
                                        edges=edges, dropout=dropout)
        self.spatial = SpatialAttnBlock(d_model, num_heads, dropout, num_nodes)
        self.temporal = TemporalAttnBlock(d_model, num_heads, dropout)

    def forward(self, h, spatial_attn_mask=None, film=None):
        """h: (B, T, N, d_model); film: (gamma, beta) each (B, d_model)"""
        B, T, N, D = h.shape

        if self.use_graph_conv:
            h_gc = h.view(B * T, N, D)
            h_gc = self.graph_conv(h_gc)
            h = h_gc.view(B, T, N, D)

        h_sp = h.reshape(B * T, N, D)
        h_sp = self.spatial(h_sp, attn_mask=spatial_attn_mask)
        h = h_sp.view(B, T, N, D)

        if film is not None:
            gamma, beta = film
            gamma = gamma.view(B, 1, 1, D)
            beta = beta.view(B, 1, 1, D)
            h = h * (1.0 + torch.tanh(gamma)) + beta

        h_tm = h.permute(0, 2, 1, 3).contiguous().view(B * N, T, D)
        h_tm = self.temporal(h_tm)
        h = h_tm.view(B, N, T, D).permute(0, 2, 1, 3).contiguous()

        return h


# ─────────────────────────────────────────────────────────────────────────────
# Graph Encoder / Decoder
# ─────────────────────────────────────────────────────────────────────────────

class GraphEncoder(nn.Module):
    """3D coords → per-joint latent: (B, T, 48) → (B, T, 16, d_latent)"""
    def __init__(self, d_latent=64, num_heads=4, depth=2, dropout=0.1,
                 num_nodes=16, edges=None, spatial_hops=2):
        super().__init__()
        self.d_latent = d_latent
        self.num_nodes = num_nodes

        self.coord_proj = nn.Linear(3, d_latent)
        self.frame_pos_emb = nn.Parameter(torch.zeros(1, 256, 1, d_latent))
        nn.init.trunc_normal_(self.frame_pos_emb, std=0.02)
        self.joint_emb = nn.Parameter(torch.zeros(1, 1, num_nodes, d_latent))
        nn.init.trunc_normal_(self.joint_emb, std=0.02)

        self.blocks = nn.ModuleList([
            STGraphBlock(d_latent, num_heads, dropout, num_nodes=num_nodes, edges=edges)
            for _ in range(depth)
        ])
        self.out_norm = nn.LayerNorm(d_latent)

        self.register_buffer(
            "spatial_attn_mask",
            build_bone_attn_mask(num_nodes, edges, device="cpu", hops=spatial_hops),
            persistent=False,
        )

    def forward(self, x):
        B, T, F_dim = x.shape
        assert F_dim == self.num_nodes * 3
        x_nodes = x.view(B, T, self.num_nodes, 3)
        h = self.coord_proj(x_nodes)
        h = h + self.joint_emb
        h = h + self.frame_pos_emb[:, :T, :, :]
        for blk in self.blocks:
            h = blk(h, spatial_attn_mask=self.spatial_attn_mask)
        h = self.out_norm(h)
        return h


class GraphDecoder(nn.Module):
    """per-joint latent → 3D coords: (B, T, 16, d_latent) → (B, T, 48)"""
    def __init__(self, d_latent=64, num_heads=4, depth=2, dropout=0.1,
                 num_nodes=16, edges=None, spatial_hops=2):
        super().__init__()
        self.d_latent = d_latent
        self.num_nodes = num_nodes

        self.in_norm = nn.LayerNorm(d_latent)
        self.blocks = nn.ModuleList([
            STGraphBlock(d_latent, num_heads, dropout, num_nodes=num_nodes, edges=edges)
            for _ in range(depth)
        ])
        self.coord_proj = nn.Linear(d_latent, 3)
        nn.init.zeros_(self.coord_proj.weight)
        nn.init.zeros_(self.coord_proj.bias)

        self.register_buffer(
            "spatial_attn_mask",
            build_bone_attn_mask(num_nodes, edges, device="cpu", hops=spatial_hops),
            persistent=False,
        )

    def forward(self, z):
        B, T, N, D = z.shape
        h = self.in_norm(z)
        for blk in self.blocks:
            h = blk(h, spatial_attn_mask=self.spatial_attn_mask)
        coords = self.coord_proj(h)
        return coords.reshape(B, T, N * 3)


# ─────────────────────────────────────────────────────────────────────────────
# Graph Denoiser
# ─────────────────────────────────────────────────────────────────────────────

class GraphDenoiser(nn.Module):
    def __init__(
        self,
        d_latent=64,
        time_emb_dim=128,
        context_dim=256,
        num_classes=12,
        num_heads=4,
        depth=4,
        dropout=0.1,
        num_nodes=16,
        edges=None,
        spatial_hops=2,
        cross_attn_every=2,
    ):
        super().__init__()
        self.d_latent = d_latent
        self.num_nodes = num_nodes
        self.depth = depth
        self.cross_attn_every = cross_attn_every
        self.num_classes = num_classes

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbedding(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.GELU(),
            nn.Linear(time_emb_dim, time_emb_dim),
        )
        # +1 for CFG null class (index num_classes)
        self.class_emb = nn.Embedding(num_classes + 1, time_emb_dim)

        self.ctx_to_film = nn.ModuleList([
            nn.Sequential(
                nn.Linear(context_dim + time_emb_dim, d_latent * 2),
                nn.GELU(),
                nn.Linear(d_latent * 2, d_latent * 2),
            )
            for _ in range(depth)
        ])

        self.in_norm = nn.LayerNorm(d_latent)
        self.joint_emb = nn.Parameter(torch.zeros(1, 1, num_nodes, d_latent))
        nn.init.trunc_normal_(self.joint_emb, std=0.02)
        self.frame_pos_emb = nn.Parameter(torch.zeros(1, 256, 1, d_latent))
        nn.init.trunc_normal_(self.frame_pos_emb, std=0.02)

        self.blocks = nn.ModuleList([
            STGraphBlock(d_latent, num_heads, dropout, num_nodes=num_nodes, edges=edges)
            for _ in range(depth)
        ])

        num_cross = max(1, depth // cross_attn_every)
        self.cross_blocks = nn.ModuleList([
            CrossAttnBlock(d_latent, context_dim, num_heads, dropout)
            for _ in range(num_cross)
        ])

        self.out_norm = nn.LayerNorm(d_latent)
        self.out_proj = nn.Linear(d_latent, d_latent)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

        self.register_buffer(
            "spatial_attn_mask",
            build_bone_attn_mask(num_nodes, edges, device="cpu", hops=spatial_hops),
            persistent=False,
        )

    def forward(self, z_t, context, time, sensor_pred):
        """
        z_t:         (B, T, N, d_latent)
        context:     (B, context_dim)
        time:        (B,)
        sensor_pred: (B,)   — int labels in [0, num_classes]
                              (num_classes value = null class for CFG)
        """
        B, T, N, D = z_t.shape

        t_emb = self.time_mlp(time.to(z_t.device))
        c_emb = self.class_emb(sensor_pred.to(z_t.device).clamp(max=self.num_classes))
        tc = t_emb + c_emb

        film_input = torch.cat([context, tc], dim=-1)

        h = self.in_norm(z_t)
        h = h + self.joint_emb
        h = h + self.frame_pos_emb[:, :T, :, :]

        cross_idx = 0
        for i, blk in enumerate(self.blocks):
            film = self.ctx_to_film[i](film_input).chunk(2, dim=-1)
            h = blk(h, spatial_attn_mask=self.spatial_attn_mask, film=film)

            if (i + 1) % self.cross_attn_every == 0 and cross_idx < len(self.cross_blocks):
                h_flat = h.reshape(B, T * N, D)
                h_flat = self.cross_blocks[cross_idx](h_flat, context)
                h = h_flat.view(B, T, N, D)
                cross_idx += 1

        h = self.out_norm(h)
        delta = self.out_proj(h)
        return z_t + delta
