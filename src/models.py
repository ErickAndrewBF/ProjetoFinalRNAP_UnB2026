from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath, Mlp, PatchEmbed, trunc_normal_

try:
    from safetensors.torch import load_file as _safetensors_load_file
except ImportError:
    _safetensors_load_file = None

NUM_CLASSES: int = 2
CLASS_NAMES: Tuple[str, ...] = ("af", "cc")
HEAD_KEYS: Tuple[str, str] = ("head.weight", "head.bias")
IMAGE_SIZE: int = 224

LOGGER = logging.getLogger(__name__)
DeviceLike = Union[str, torch.device]
ImageSize = Union[int, Tuple[int, int]]


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = True) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        if return_attn:
            return ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(B, N, C))


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-4, inplace: bool = False) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        init_values: float = 1e-4,
        drop_path: float = 0.1,
        mlp_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim, init_values=init_values)
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=mlp_dropout,
        )
        self.ls2 = LayerScale(dim, init_values=init_values)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))
        x = x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))
        return x


def resample_abs_pos_embed(
    posemb: torch.Tensor,
    new_size: Tuple[int, int],
    old_size: Tuple[int, int],
    interpolation: str = "bicubic",
    antialias: bool = True,
) -> torch.Tensor:
    if new_size == old_size:
        return posemb
    posemb = rearrange(posemb, "b (h w) c -> b c h w", h=old_size[0], w=old_size[1])
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, antialias=antialias)
    return rearrange(posemb, "b c h w -> b (h w) c")


class VisionTransformer(nn.Module):
    def __init__(
        self,
        img_size: ImageSize = IMAGE_SIZE,
        patch_size: int = 16,
        in_chans: int = 3,
        num_classes: int = NUM_CLASSES,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        block_fn: Any = Block,
        drop_path_rate: float = 0.1,
        mlp_dropout: float = 0.0,
        init_values: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.depth = depth
        self.num_heads = num_heads

        if isinstance(img_size, int):
            self.grid_size = (img_size // patch_size, img_size // patch_size)
        else:
            self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)

        self.patch_embed = PatchEmbed(
            img_size=None, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        num_patches = self.grid_size[0] * self.grid_size[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.blocks = nn.Sequential(
            *[
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                    drop_path=drop_path_rate,
                    mlp_dropout=mlp_dropout,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)
        nn.init.constant_(self.head.weight, 0)
        nn.init.constant_(self.head.bias, -math.log(max(num_classes, 2)))

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        return {"pos_embed", "cls_token"}

    def _init_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x) + self.pos_embed
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        return self.norm(self.blocks(x))

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_head(self.forward_features(x))


class JumboBlock(Block):
    def __init__(self, J: int, dim: int, num_heads: int, **kwargs: Any) -> None:
        super().__init__(dim=dim, num_heads=num_heads, **kwargs)
        self.J = J
        self.jumbo_dim = int(J * dim)
        self.norm3 = nn.LayerNorm(self.jumbo_dim)
        self.drop_path3 = DropPath(kwargs.get("drop_path", 0.1))
        del self.ls1, self.ls2

    def forward(
        self, x: torch.Tensor, shared_jumbo_mlp: nn.Module, return_attn: bool = False
    ) -> torch.Tensor:
        if return_attn:
            return self.attn(self.norm1(x), return_attn=True)
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x_jumbo = rearrange(x[:, : self.J, :], "b l d -> b (l d)")
        x_jumbo = x_jumbo + self.drop_path3(shared_jumbo_mlp(self.norm3(x_jumbo)))
        x_patches = x[:, self.J :, :]
        x_patches = x_patches + self.drop_path2(self.mlp(self.norm2(x_patches)))
        x_jumbo = rearrange(x_jumbo, "b (l d) -> b l d", d=x_patches.shape[-1])
        return torch.cat([x_jumbo, x_patches], dim=1)


class Jumbo(VisionTransformer):
    def __init__(
        self, J: int = 3, device: Optional[DeviceLike] = None, **kwargs: Any
    ) -> None:
        kwargs["block_fn"] = lambda **b_kw: JumboBlock(J, **b_kw)
        super().__init__(**kwargs)
        self.device = device
        self.J = J
        self.jumbo_dim = int(J * self.embed_dim)
        del self.cls_token
        self.jumbo_token = nn.Parameter(torch.zeros(1, J, self.embed_dim))
        self.head = nn.Linear(self.embed_dim + self.jumbo_dim, self.num_classes)
        self.norm = nn.LayerNorm(self.embed_dim)
        self.jumbo_mlp = Mlp(
            in_features=self.jumbo_dim,
            hidden_features=int(self.jumbo_dim * 4),
            act_layer=nn.GELU,
            drop=0.0,
        )
        if device is not None:
            self.to(device)
        trunc_normal_(self.jumbo_token, std=0.02)
        self.apply(self._init_weights)
        nn.init.constant_(self.head.weight, 0)
        nn.init.constant_(self.head.bias, -math.log(max(self.num_classes, 2)))

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        return {"pos_embed", "jumbo_token"}

    def get_attn(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(img) + self.pos_embed
        x = torch.cat([self.jumbo_token.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks[:-1]:
            x = block(x, self.jumbo_mlp)
        attn = self.blocks[-1](x, self.jumbo_mlp, return_attn=True)
        jumbo_attn = attn[:, :, : self.J, self.J :].mean(dim=(1, 2))
        return rearrange(
            jumbo_attn, "b (h w) -> b h w", h=self.grid_size[0], w=self.grid_size[1]
        )

    def forward_features(self, img: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(img) + self.pos_embed
        x = torch.cat([self.jumbo_token.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x, self.jumbo_mlp)
        return self.norm(x)

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        x_jumbo = rearrange(x[:, : self.J, :], "b l d -> b (l d)")
        x_patches = x[:, self.J :, :].mean(dim=1)
        return self.head(torch.cat([x_jumbo, x_patches], dim=-1))


_SIZE_SPECS: Dict[str, Tuple[int, int, int]] = {
    "pico": (96, 3, 6),
    "nano": (128, 4, 6),
    "tiny": (192, 3, 6),
    "small": (384, 6, 6),
    "base": (768, 12, 3),
}

JUMBO_CONFIGS: Dict[str, Dict[str, Any]] = {
    size: {
        "img_size": IMAGE_SIZE,
        "patch_size": 16,
        "in_chans": 3,
        "embed_dim": embed_dim,
        "depth": 12,
        "num_heads": num_heads,
        "mlp_ratio": 4.0,
        "drop_path_rate": 0.1,
        "mlp_dropout": 0.0,
        "init_values": 1e-4,
        "J": J,
    }
    for size, (embed_dim, num_heads, J) in _SIZE_SPECS.items()
}

JUMBO_HF_URLS: Dict[str, str] = {
    size: f"https://huggingface.co/antofuller/jumbo/resolve/main/jumbo_{size}.pth"
    for size in _SIZE_SPECS
}
DEFAULT_WEIGHTS_DIR: Path = Path(__file__).resolve().parents[1] / "weights" / "jumbo"


def resolve_jumbo_pretrained_path(
    size: str, pretrained_path: Optional[Union[str, Path]] = None
) -> Path:
    """Devuelve la ruta local de los pesos de Jumbo; si no existe, los descarga de HuggingFace."""
    if pretrained_path is not None:
        path = Path(pretrained_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"No existe el archivo de pesos Jumbo: '{path}'.")
        return path

    if size not in JUMBO_HF_URLS:
        raise ValueError(f"No hay URL de HuggingFace para Jumbo size={size!r}.")

    DEFAULT_WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    target = DEFAULT_WEIGHTS_DIR / f"jumbo_{size}.pth"
    if not target.is_file():
        url = JUMBO_HF_URLS[size]
        LOGGER.info("Descargando pesos pre-entrenados de Jumbo-%s desde %s ...", size, url)
        torch.hub.download_url_to_file(url, str(target), progress=True)
    return target

def get_jumbo_config(size: str = "base", num_classes: int = NUM_CLASSES) -> Dict[str, Any]:
    if size not in JUMBO_CONFIGS:
        raise ValueError(f"Tamaño Jumbo desconocido: {size!r}.")
    return {**JUMBO_CONFIGS[size], "num_classes": int(num_classes)}


def load_pretrained_weights(model: Jumbo, pretrained_path: Union[str, Path]) -> Jumbo:
    path = Path(pretrained_path)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    for key in HEAD_KEYS:
        state_dict.pop(key, None)
    model.load_state_dict(state_dict, strict=False)
    LOGGER.info("Pesos pre-entrenados de Jumbo cargados desde: %s", path)
    return model


def build_jumbo(
    size: str = "base",
    num_classes: int = NUM_CLASSES,
    pretrained: bool = False,
    pretrained_path: Optional[Union[str, Path]] = None,
    device: Optional[DeviceLike] = None,
    **overrides: Any,
) -> Jumbo:
    config = get_jumbo_config(size, num_classes=num_classes)
    config.update(overrides)
    num_classes = int(config.pop("num_classes"))
    J = int(config.pop("J"))
    model = Jumbo(J=J, device=device, num_classes=num_classes, **config)
    if pretrained or pretrained_path is not None:
        resolved_path = resolve_jumbo_pretrained_path(size, pretrained_path)
        load_pretrained_weights(model, resolved_path)
    return model


TIMM_VIT_ALIASES: Dict[str, str] = {
    "vit_tiny": "vit_tiny_patch16_224",
    "vit_tiny_patch16_224": "vit_tiny_patch16_224",
    "vit_small": "vit_small_patch16_224",
    "vit_small_patch16_224": "vit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
    "vit_base_patch16_224": "vit_base_patch16_224",
}

TIMM_CNN_ALIASES: Dict[str, str] = {
    "resnet18": "resnet18",
    "resnet34": "resnet34",
    "resnet50": "resnet50",
    "convnext_tiny": "convnext_tiny",
}

TIMM_ARCH_ALIASES: Dict[str, str] = {**TIMM_VIT_ALIASES, **TIMM_CNN_ALIASES}
VALID_ARCHS: Tuple[str, ...] = ("jumbo",) + tuple(sorted(TIMM_ARCH_ALIASES))


def _create_timm_backbone(
    model_name: str, pretrained: bool, num_classes: int
) -> Tuple[nn.Module, bool]:
    if not pretrained:
        return (
            timm.create_model(model_name, pretrained=False, num_classes=num_classes),
            False,
        )
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
    return model, True


class TimmViTWrapper(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        device: Optional[DeviceLike] = None,
    ) -> None:
        super().__init__()
        self.model_name = TIMM_VIT_ALIASES[model_name.lower()]
        self.num_classes = int(num_classes)
        self.model, self.pretrained = _create_timm_backbone(
            self.model_name, bool(pretrained), self.num_classes
        )
        self.J = 1
        self.embed_dim = int(self.model.embed_dim)
        grid = getattr(getattr(self.model, "patch_embed", None), "grid_size", None)
        self.grid_size = (
            tuple(int(g) for g in grid) if grid else (IMAGE_SIZE // 16, IMAGE_SIZE // 16)
        )
        if device is not None:
            self.to(device)

    @property
    def num_patches(self) -> int:
        return int(self.grid_size[0] * self.grid_size[1])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_features(x)

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        return self.model.forward_head(x)

    def no_weight_decay(self) -> set:
        inner = (
            self.model.no_weight_decay()
            if hasattr(self.model, "no_weight_decay")
            else set()
        )
        own = {name for name, _ in self.named_parameters()}
        return {f"model.{name}" for name in inner} & own

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class TimmCNNWrapper(nn.Module):
    """Adaptador de CNN (ResNet/ConvNeXt) al esquema de Tokens de PCNN (Ecuación 2 del Paper 1):
    Aplana el mapa espacial conv (B, D, H, W) -> (B, H*W, D) y antepone un token [CLS] + pos_embed.
    """

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        device: Optional[DeviceLike] = None,
    ) -> None:
        super().__init__()
        self.model_name = TIMM_CNN_ALIASES[model_name.lower()]
        self.num_classes = int(num_classes)
        self.model, self.pretrained = _create_timm_backbone(
            self.model_name, bool(pretrained), self.num_classes
        )
        self.J = 1
        self.embed_dim = int(self.model.num_features)
        self.grid_size = (7, 7)
        num_patches = self.grid_size[0] * self.grid_size[1]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, self.embed_dim))
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.pos_embed, std=0.02)
        if device is not None:
            self.to(device)

    @property
    def num_patches(self) -> int:
        return int(self.grid_size[0] * self.grid_size[1])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.model.forward_features(x)  # (B, D, H, W)
        if feat.shape[-2:] != self.grid_size:
            feat = F.adaptive_avg_pool2d(feat, self.grid_size)
        patches = rearrange(feat, "b d h w -> b (h w) d")
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat([cls, patches], dim=1) + self.pos_embed

    def forward_head(self, z: torch.Tensor) -> torch.Tensor:
        # En CNN, el clasificador C original opera sobre el average pooling de los parches (z[:, 1:])
        pooled = z[:, 1:].mean(dim=1)
        head = getattr(self.model, "fc", getattr(self.model, "head", None))
        if hasattr(head, "fc"):
            return head.fc(pooled)
        return head(pooled)

    def no_weight_decay(self) -> set:
        return {"cls_token", "pos_embed"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_model(
    arch: str = "jumbo",
    num_classes: int = NUM_CLASSES,
    size: str = "base",
    pretrained: bool = False,
    pretrained_path: Optional[Union[str, Path]] = None,
    device: Optional[DeviceLike] = None,
    **overrides: Any,
) -> nn.Module:
    key = str(arch).strip().lower()
    if key == "jumbo":
        return build_jumbo(
            size=size,
            num_classes=num_classes,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            device=device,
            **overrides,
        )
    
    model = None
    if key in TIMM_VIT_ALIASES:
        model = TimmViTWrapper(key, pretrained=pretrained, num_classes=num_classes, device=device)
    elif key in TIMM_CNN_ALIASES:
        model = TimmCNNWrapper(key, pretrained=pretrained, num_classes=num_classes, device=device)
    else:
        raise ValueError(f"Arquitectura desconocida: {arch!r}. Opciones: {list(VALID_ARCHS)}")

    if pretrained_path is not None:
        load_pretrained_weights(model, pretrained_path)
    return model