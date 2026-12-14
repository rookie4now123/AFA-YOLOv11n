import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.modules.conv import Conv
# ==============================================================================
# 1. 2D Haar Wavelet Helpers (Algorithm 1)
# ==============================================================================
def dwt_2d(x):
    """2D Discrete Haar Wavelet Transform with Dynamic Padding"""
    B, C, H, W = x.shape
    
    # Pad if dimensions are odd to prevent slicing crashes
    pad_h = H % 2
    pad_w = W % 2
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, pad_w, 0, pad_h))

    # Extract 2x2 spatial patches
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]

    # Haar transform filter calculations (Equation 1)
    LL = (x00 + x01 + x10 + x11) / 2.0  # Low-frequency approximation
    LH = (x00 - x01 + x10 - x11) / 2.0  # Horizontal high-frequency
    HL = (x00 + x01 - x10 - x11) / 2.0  # Vertical high-frequency
    HH = (x00 - x01 - x10 + x11) / 2.0  # Diagonal high-frequency

    # Stack subbands -> Output shape: [B, 4C, H/2, W/2]
    return torch.cat([LL, LH, HL, HH], dim=1)

def iwt_2d(x, target_size=None):
    """2D Inverse Haar Wavelet Transform"""
    B, C4, H_half, W_half = x.shape
    C = C4 // 4
    
    # Unpack the 4 sub-bands
    LL = x[:, 0:C, :, :]
    LH = x[:, C:2*C, :, :]
    HL = x[:, 2*C:3*C, :, :]
    HH = x[:, 3*C:4*C, :, :]

    # Inverse Haar calculations to recover spatial pixels
    x00 = (LL + LH + HL + HH) / 2.0
    x01 = (LL - LH + HL - HH) / 2.0
    x10 = (LL + LH - HL - HH) / 2.0
    x11 = (LL - LH - HL + HH) / 2.0

    # Reconstruct the interleaved spatial tensor
    out = torch.empty(B, C, H_half * 2, W_half * 2, device=x.device, dtype=x.dtype)
    out[..., 0::2, 0::2] = x00
    out[..., 0::2, 1::2] = x01
    out[..., 1::2, 0::2] = x10
    out[..., 1::2, 1::2] = x11

    # Crop out padding if the original input had odd dimensions
    if target_size is not None:
        out = out[:, :, :target_size[0], :target_size[1]]
    return out

# ==============================================================================
# 2. Wavelet Transform Conv Network (HWT - Eq 6, 7, 8)
# ==============================================================================
class HWT(nn.Module):
    """
    Cascaded 2-Level Wavelet Convolution Module from MS-YOLOv11.
    Replaces C3K2 modules in the backbone.
    """
    def __init__(self, c):
        super().__init__()
        # Level 1 depthwise convolution (operates on 4 sub-bands simultaneously)
        # k=3, padding=1, groups=c*4 makes it depthwise (very memory efficient)
        self.conv1 = nn.Conv2d(c * 4, c * 4, 3, 1, 1, groups=c * 4, bias=False)
        self.scale1 = nn.Parameter(torch.ones(1, c * 4, 1, 1)) # Learnable channel scaling

        # Level 2 depthwise convolution (operates recursively on LL approximation)
        self.conv2 = nn.Conv2d(c * 4, c * 4, 3, 1, 1, groups=c * 4, bias=False)
        self.scale2 = nn.Parameter(torch.ones(1, c * 4, 1, 1))

        # Standard YOLO normalization and activation for the residual
        self.bn = nn.BatchNorm2d(c)
        self.act = nn.SiLU()

    def forward(self, x):
        original_shape = (x.shape[2], x.shape[3]) # H, W
        C = x.shape[1]

        # ---------------------------------------------
        # LEVEL 1 DECOMPOSITION (Eq 6)
        # ---------------------------------------------
        w1 = dwt_2d(x) 
        LL1_shape = (w1.shape[2], w1.shape[3]) # H/2, W/2
        
        # Split out the Low Frequency (LL) to pass to Level 2
        LL1 = w1[:, :C]

        # ---------------------------------------------
        # LEVEL 2 DECOMPOSITION & CONV (Eq 6 & 7)
        # ---------------------------------------------
        w2 = dwt_2d(LL1)
        
        # Apply depthwise conv to level 2 and scale (Eq 7)
        w2_conv = self.conv2(w2) * self.scale2
        
        # Inverse WT back to level 1 size (Z^(2) in Eq 8)
        Z2 = iwt_2d(w2_conv, target_size=LL1_shape)

        # ---------------------------------------------
        # MERGE & RECONSTRUCT (Eq 8)
        # ---------------------------------------------
        # Apply depthwise conv to level 1 and scale (Eq 7)
        w1_conv = self.conv1(w1) * self.scale1
        
        # Z^(1) = IWT( Y_LL^(1) + Z^(2), Y_LH, Y_HL, Y_HH )
        # Add Z2 to the LL part of level 1
        Y_LL_1 = w1_conv[:, :C] + Z2
        Y_High_1 = w1_conv[:, C:]
        
        w1_merged = torch.cat([Y_LL_1, Y_High_1], dim=1)
        
        # Final IWT back to original size
        out = iwt_2d(w1_merged, target_size=original_shape)

        # Residual connection (standard for YOLO feature blocks)
        return self.act(self.bn(out + x))
    
    #### FCDM
class FCDM(nn.Module):
    """
    Fourier Convolution Dual-Domain Fusion Module (FCDM).
    Combines multi-scale spatial convolution operations with global feature 
    capturing in the frequency domain via 2D Fast Fourier Transforms.
    """
    # CHANGED: Accept a single argument 'c' to fix YAML parsing
    def __init__(self, c):
        super().__init__()
        self.c1 = c
        self.c2 = c
        
        # We split the channels in half for the two spatial branches
        c_half = c // 2
        
        # ---------------------------------------------------------
        # 1. Spatial Domain Operations (Equation 1)
        # ---------------------------------------------------------
        # Initial 1x1 conv to adjust dimensions before splitting
        self.spat_conv_in = Conv(c, c, k=1, s=1)
        
        # Branch 1: 3x3 Depth-wise Separable Convolution
        self.spat_dw3 = Conv(c_half, c_half, k=3, s=1, p=1, g=c_half) # Depthwise
        self.spat_pw3 = Conv(c_half, c_half, k=1, s=1)                # Pointwise
        
        # Branch 2: 5x5 Depth-wise Separable Convolution
        self.spat_dw5 = Conv(c_half, c_half, k=5, s=1, p=2, g=c_half) # Depthwise
        self.spat_pw5 = Conv(c_half, c_half, k=1, s=1)                # Pointwise

        # ---------------------------------------------------------
        # 2. Frequency Domain Operations (Equation 2)
        # ---------------------------------------------------------
        self.freq_conv1 = Conv(c, c, k=1, s=1)
        self.freq_conv2 = Conv(c, c, k=1, s=1)
        self.freq_inv_conv = Conv(c, c, k=1, s=1)
        
        # ---------------------------------------------------------
        # 3. Dual-Domain Fusion (Equation 3)
        # ---------------------------------------------------------
        self.fusion_conv = Conv(c, c, k=1, s=1)

    def forward(self, x):
        # ==========================================
        # STEP 1: Spatial Domain Processing
        # ==========================================
        x_in = self.spat_conv_in(x)
        
        # Split into two branches along the channel dimension
        x1, x2 = torch.chunk(x_in, 2, dim=1)
        
        # Apply Depthwise Separable Convolutions
        out1 = self.spat_pw3(self.spat_dw3(x1))
        out2 = self.spat_pw5(self.spat_dw5(x2))
        
        # Concatenate spatial features
        f_spatial = torch.cat([out1, out2], dim=1)
        
        # ==========================================
        # STEP 2: Frequency Domain Processing
        # ==========================================
        # Pass spatial features through 1x1 convs before FFT
        f1 = self.freq_conv1(f_spatial)
        f2 = self.freq_conv2(f_spatial)

        #Cast to float32 to bypass cuFFT half-precision power-of-2 limitation
        f1_fp32 = f1.to(torch.float32)
        f2_fp32 = f2.to(torch.float32)
        # Apply Real 2D Fast Fourier Transform (rfft2)
        # norm='ortho' scales the transform to preserve signal energy
        freq1 = torch.fft.rfft2(f1_fp32, norm='ortho')
        freq2 = torch.fft.rfft2(f2_fp32, norm='ortho')
        
        # Element-wise multiplication in the frequency domain
        freq_fused = freq1 * freq2
        
        # Inverse Real 2D FFT to bring back to spatial domain
        f_freq_fp32 = torch.fft.irfft2(
            freq_fused, 
            s=(f_spatial.shape[2], f_spatial.shape[3]), 
            norm='ortho'
        )
        f_freq = f_freq_fp32.to(f1.dtype)
        
        f_freq = self.freq_inv_conv(f_freq)
        
        # ==========================================
        # STEP 3: Dual-Domain Fusion
        # ==========================================
        # Element-wise summation of spatial and frequency features
        out = self.fusion_conv(f_spatial + f_freq)
        
        return out

####DAM
class DAM(nn.Module):
    """
    Deformable Attention Module (DAM).
    Captures global context by dynamically sampling key/value pairs using 
    learned offsets, avoiding the OOM issues of dense N x N attention.
    """
    def __init__(self, dim, num_heads=4, groups=4, r=2):
        super().__init__()
        self.r = r  # Downsample factor for reference grid (saves memory)
        self.num_heads = num_heads
        self.groups = groups
        self.head_dim = dim // num_heads
        
        # Q, K, V Projections (Equation 19)
        self.q_proj = nn.Conv2d(dim, dim, 1)
        self.k_proj = nn.Conv2d(dim, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)
        
        # Offset Generation Network (Equation 13)
        self.offset_net = nn.Sequential(
            nn.Conv2d(dim, dim, 5, 1, 2, groups=dim, bias=False), # Depthwise
            nn.GroupNorm(1, dim),                                 # LayerNorm equivalent
            nn.GELU(),
            nn.Conv2d(dim, 2 * groups, 1, 1, 0)                   # 2D offsets per group
        )
        
        # Feed Forward Network (Equation 28)
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1)
        )
        
        # Normalization layers
        self.norm1 = nn.GroupNorm(1, dim)
        self.norm2 = nn.GroupNorm(1, dim)

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x
        
        # 1. Pre-Normalization
        x_norm = self.norm1(x)
        
        # 2. Generate Queries
        q = self.q_proj(x_norm)
        
        # 3. Create Downsampled Reference Grid (Avoids OOM for high-res images)
        H_s, W_s = max(1, H // self.r), max(1, W // self.r)
        x_down = F.adaptive_avg_pool2d(x_norm, (H_s, W_s))
        
        # 4. Generate & Normalize Offsets (Equation 15)
        offsets = self.offset_net(x_down) # [B, 2*groups, H_s, W_s]
        offsets = torch.tanh(offsets)     # Bound offsets to [-1, 1]
        
        # 5. Build Base Grid (Equation 16)
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H_s, device=x.device, dtype=x.dtype), 
            torch.arange(W_s, device=x.device, dtype=x.dtype), 
            indexing='ij'
        )
        grid_x = 2.0 * grid_x / max(W_s - 1, 1) - 1.0
        grid_y = 2.0 * grid_y / max(H_s - 1, 1) - 1.0
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0) # [1, H_s, W_s, 2]
        base_grid = base_grid.repeat(B * self.groups, 1, 1, 1)         # [B*G, H_s, W_s, 2]
        
        # 6. Apply Offsets to Grid (Equation 17)
        offsets = offsets.view(B * self.groups, 2, H_s, W_s).permute(0, 2, 3, 1) 
        deformed_grid = base_grid + offsets
        
        # 7. Sample Keys and Values using Deformed Grid (Equation 18)
        x_grouped = x_norm.view(B * self.groups, C // self.groups, H, W)
        sampled_x = F.grid_sample(x_grouped, deformed_grid, mode='bilinear', align_corners=True, padding_mode='border')
        sampled_x = sampled_x.view(B, C, H_s, W_s)
        
        k = self.k_proj(sampled_x)
        v = self.v_proj(sampled_x)
        
        # 8. Multi-Head Attention (Equations 20 & 21)
        q = q.view(B, self.num_heads, self.head_dim, H * W).transpose(2, 3)     # [B, heads, HW, head_dim]
        k = k.view(B, self.num_heads, self.head_dim, H_s * W_s)                 # [B, heads, head_dim, N_s]
        v = v.view(B, self.num_heads, self.head_dim, H_s * W_s).transpose(2, 3) # [B, heads, N_s, head_dim]
        
        attn = (q @ k) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(2, 3).reshape(B, C, H, W) 
        out = self.out_proj(out)
        
        # 9. First Residual
        x = residual + out
        
        # 10. Feed Forward Network (Equation 28)
        x = x + self.ffn(self.norm2(x))
        
        return x

# ==============================================================================
# 2. DAF - The Wrapper Module
# ==============================================================================
class DAF(nn.Module):
    """
    Deformable Attention Global Feature and Local Feature Fusion Module.
    Designed as a direct, lightweight replacement for YOLOv11's C2PSA module.
    """
    # CHANGED: Accept a single channel argument 'c' to fix YOLO YAML parsing
    def __init__(self, c, n=1, e=0.5):
        super().__init__()
        c1 = c
        c2 = c
        c_ = int(c2 * e) # hidden channels
        
        # Split projection (similar to C2f/C2PSA logic)
        self.cv1 = Conv(c1, 2 * c_, 1, 1)
        
        # Sequential Deformable Attention Modules
        self.m = nn.Sequential(*(DAM(c_) for _ in range(n)))
        
        # Output fusion projection
        self.cv2 = Conv(2 * c_, c2, 1)

    def forward(self, x):
        # 1. Pass through Conv layer and split into local (a) and global (b) features
        a, b = self.cv1(x).chunk(2, dim=1)
        
        # 2. Global feature 'b' undergoes the Deformable Attention Module (DAM)
        b = self.m(b)
        
        # 3. Concatenate local features and global attention features, then project
        return self.cv2(torch.cat((a, b), dim=1))