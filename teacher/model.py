"""SE-ResNet Policy + WDL Value + Auxiliary Score Teacher Network for Jungle Chess.

Architecture (inspired by AlphaZero, KataGo, and Leela Chess Zero):
  * Input:  (B, 26, 9, 7) canonical side-to-move tensor (own den always at (8,3),
            enemy den at (0,3)).
  * Trunk:  Conv3x3 stem -> N Residual Blocks with Squeeze-and-Excitation (SE)
            global context pooling (essential so every square knows global
            material, whether the enemy Elephant is alive, and the den race).
  * Heads:
      1. Policy head: (B, 4, 9, 7) -> (B, 252) logits over exact bijective
         (canonical_dir * 63 + canonical_from_sq) action space.
      2. WDL Value head: (B, 3) logits -> softmax (P_win, P_draw, P_loss).
         Expected value V = P_win - P_loss in [-1, 1].
      3. Auxiliary score head: (B,) scalar in [-1, 1] predicting the KataGo-style
         final-game score/material margin from side-to-move's view (accelerates
         early trunk learning from scratch).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_CHANNELS = 26
BOARD_H = 9
BOARD_W = 7
NUM_SQ = BOARD_H * BOARD_W      # 63
NUM_ACTIONS = 4 * NUM_SQ        # 252

PRESETS = {
    "tiny":   {"channels": 64,  "num_blocks": 4,  "se_ratio": 4},
    "small":  {"channels": 96,  "num_blocks": 6,  "se_ratio": 4},
    "medium": {"channels": 128, "num_blocks": 10, "se_ratio": 4},
    "large":  {"channels": 192, "num_blocks": 12, "se_ratio": 4},
}


class SEBlock(nn.Module):
    """Squeeze-and-Excitation global context block (KataGo / Lc0 style)."""

    def __init__(self, channels: int, se_ratio: int = 4):
        super().__init__()
        mid = max(16, channels // se_ratio)
        self.fc1 = nn.Linear(channels * 2, mid)
        self.fc2 = nn.Linear(mid, channels * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Global mean + global max pooling over the 9x7 board.
        b, c, _, _ = x.shape
        g_mean = x.mean(dim=(2, 3))
        g_max = x.amax(dim=(2, 3))
        g = torch.cat([g_mean, g_max], dim=1)
        h = F.relu(self.fc1(g), inplace=True)
        scale_bias = self.fc2(h)
        scale, bias = scale_bias.chunk(2, dim=1)
        return x * torch.sigmoid(scale).view(b, c, 1, 1) + bias.view(b, c, 1, 1)


class ResSEBlock(nn.Module):
    """Pre-activation-like residual conv block with Squeeze-and-Excitation."""

    def __init__(self, channels: int, se_ratio: int = 4):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.se = SEBlock(channels, se_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.relu(x + h, inplace=True)


class JungleTeacherNet(nn.Module):
    """Policy + WDL Value + Auxiliary Score SE-ResNet for Jungle Chess."""

    def __init__(self, in_channels: int = OBS_CHANNELS, channels: int = 128,
                 num_blocks: int = 10, se_ratio: int = 4):
        super().__init__()
        self.in_channels = in_channels
        self.channels = channels
        self.num_blocks = num_blocks
        self.se_ratio = se_ratio

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [ResSEBlock(channels, se_ratio) for _ in range(num_blocks)]
        )

        # Policy head: preserves spatial (4, 9, 7) -> flattened (252,)
        self.pol_conv1 = nn.Conv2d(channels, 32, 1, bias=False)
        self.pol_bn1 = nn.BatchNorm2d(32)
        self.pol_conv2 = nn.Conv2d(32, 4, 1, bias=True)

        # Value (WDL + Aux score margin) head: global mean+max + spatial conv
        self.val_conv = nn.Conv2d(channels, 16, 1, bias=False)
        self.val_bn = nn.BatchNorm2d(16)
        val_in = 16 * NUM_SQ + channels * 2
        self.val_fc1 = nn.Linear(val_in, 256)
        self.wdl_head = nn.Linear(256, 3)       # [win, draw, loss] logits
        self.aux_head = nn.Linear(256, 1)       # KataGo-style final score/material margin in [-1, 1]

        # Initialize final heads small so initial policy is near-uniform and
        # initial WDL is balanced (critical for stable RL from scratch).
        nn.init.zeros_(self.pol_conv2.bias)
        nn.init.normal_(self.pol_conv2.weight, std=0.01)
        nn.init.zeros_(self.wdl_head.bias)
        nn.init.normal_(self.wdl_head.weight, std=0.01)
        nn.init.zeros_(self.aux_head.bias)
        nn.init.normal_(self.aux_head.weight, std=0.01)

    def forward(self, x: torch.Tensor):
        """Return (policy_logits [B,252], wdl_logits [B,3], aux_score [B])."""
        h = self.stem(x)
        for blk in self.blocks:
            h = blk(h)

        # Policy
        p = F.relu(self.pol_bn1(self.pol_conv1(h)), inplace=True)
        pol_logits = self.pol_conv2(p).reshape(x.shape[0], NUM_ACTIONS)

        # Value (spatial + global pooled features)
        v_sp = F.relu(self.val_bn(self.val_conv(h)), inplace=True).flatten(1)
        v_gl = torch.cat([h.mean(dim=(2, 3)), h.amax(dim=(2, 3))], dim=1)
        v = F.relu(self.val_fc1(torch.cat([v_sp, v_gl], dim=1)), inplace=True)
        wdl_logits = self.wdl_head(v)
        aux_score = torch.tanh(self.aux_head(v).squeeze(-1))
        return pol_logits, wdl_logits, aux_score

    @torch.no_grad()
    def predict_batched(self, obs: torch.Tensor, legal_mask: torch.Tensor,
                        use_amp: bool = False):
        """Run inference and return (policy_probs [B,252], wdl_probs [B,3]) fp32."""
        dev_type = obs.device.type
        amp_enabled = use_amp and (dev_type == "cuda") and torch.cuda.is_bf16_supported()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            pol_logits, wdl_logits, _ = self.forward(obs)
        pol_logits = pol_logits.float()
        wdl_logits = wdl_logits.float()
        masked = pol_logits.masked_fill(legal_mask == 0, -1e9)
        pol_probs = F.softmax(masked, dim=-1)
        # Ensure exact 0 on illegal moves even if all moves were somehow masked.
        pol_probs = pol_probs * legal_mask.float()
        denom = pol_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        pol_probs = pol_probs / denom
        wdl_probs = F.softmax(wdl_logits, dim=-1)
        return pol_probs, wdl_probs

    def config_dict(self):
        return {
            "in_channels": self.in_channels,
            "channels": self.channels,
            "num_blocks": self.num_blocks,
            "se_ratio": self.se_ratio,
        }


def build_teacher(preset: str = "medium", channels: int = 0,
                  num_blocks: int = 0) -> JungleTeacherNet:
    cfg = dict(PRESETS.get(preset, PRESETS["medium"]))
    if channels > 0:
        cfg["channels"] = channels
    if num_blocks > 0:
        cfg["num_blocks"] = num_blocks
    return JungleTeacherNet(
        in_channels=OBS_CHANNELS,
        channels=cfg["channels"],
        num_blocks=cfg["num_blocks"],
        se_ratio=cfg["se_ratio"],
    )


def load_teacher_checkpoint(path: str, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = JungleTeacherNet(
        in_channels=cfg.get("in_channels", OBS_CHANNELS),
        channels=cfg.get("channels", 128),
        num_blocks=cfg.get("num_blocks", 10),
        se_ratio=cfg.get("se_ratio", 4),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def flip_horizontal_batch(obs: torch.Tensor, policy: torch.Tensor = None):
    """Exact left-right mirror symmetry of Jungle Chess across column 3.

    obs:    (B, 26, 9, 7)
    policy: (B, 252) representing (B, 4, 9, 7) with dirs [UP, DOWN, LEFT, RIGHT]
    """
    obs_f = torch.flip(obs, dims=[-1])
    if policy is None:
        return obs_f
    p = policy.reshape(-1, 4, BOARD_H, BOARD_W)
    p = torch.flip(p, dims=[-1])
    p = p[:, [0, 1, 3, 2], :, :]
    return obs_f, p.reshape(-1, NUM_ACTIONS)
