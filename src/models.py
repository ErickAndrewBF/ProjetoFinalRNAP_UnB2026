"""Modelo Jumbo ViT para clasificación binaria de Tephritidae (Fase 2).

Este módulo implementa lo descrito en ``cline_docs/plan_fase2.md``: un Vision
Transformer (``ViT-Base/16``) adaptado con *Jumbo Tokens* para clasificar imágenes
de ala de mosca de la fruta en dos clases (``af`` = *Anastrepha*, ``cc`` =
*Ceratitis*).

Portado desde ``referencias_codigo/jumbo``:

* ``models/vision_transformer.py`` -> :class:`Attention`, :class:`LayerScale`,
  :class:`Block`, :class:`VisionTransformer` y :func:`resample_abs_pos_embed`.
* ``models/jumbo.py`` -> :class:`JumboBlock` y :class:`Jumbo`.
* ``configs.py`` -> :data:`JUMBO_CONFIGS` y :func:`get_jumbo_config`.

Idea central (Jumbo Tokens)
---------------------------
En lugar de un único token ``[CLS]``, el modelo antepone ``J`` tokens ``jumbo``
(``J = 3`` en ``base``). Todos los tokens pasan por la atención multi-cabeza de
cada bloque, pero el MLP se reparte de forma especializada:

* los ``J`` tokens jumbo se aplanan a un vector de ``J * embed_dim`` y pasan por
  **un único MLP compartido** (``jumbo_mlp``, de nivel superior: el mismo módulo
  en los ``depth`` bloques), normalizado antes con ``norm3``;
* los tokens de parche pasan por el MLP ``4x`` habitual (``mlp``).

La cabeza de clasificación concatena los ``J`` tokens jumbo aplanados con el
promedio de los tokens de parche::

    logits = head(cat([x_jumbo.flatten(start_dim=1), x_patches.mean(dim=1)]))
           = Linear(embed_dim + J * embed_dim -> num_classes)

Configuración ``base``: ``img_size=224``, ``patch_size=16`` (``14x14 = 196``
parches), ``embed_dim=768``, ``depth=12``, ``num_heads=12``, ``J=3`` ->
``jumbo_dim = 2304``, ``jumbo_mlp = Mlp(2304 -> 9216 -> 2304)`` y
``head = Linear(3072 -> 2)``.

Diferencias deliberadas respecto al repositorio original
--------------------------------------------------------
* ``Jumbo(J, device=None, ...)``: el modelo **no** se mueve a ningún dispositivo
  dentro del constructor; sólo si ``device`` se pasa explícitamente (plan 4.4).
* :meth:`Jumbo.no_weight_decay` devuelve ``{"pos_embed", "jumbo_token"}`` porque
  no existe ``cls_token`` (plan 4.5).
* :func:`build_jumbo` centraliza la instanciación y la carga opcional de pesos
  preentrenados descartando ``head.weight``/``head.bias`` (plan 4.6).

Uso
---
::

    import torch
    from src.models import build_jumbo

    model = build_jumbo("base", num_classes=2)      # af=0, cc=1
    logits = model(torch.randn(8, 3, 224, 224))     # (8, 2)

Smoke-test de validación (sección 7 de ``plan_fase2.md``)::

    env/bin/python -m src.models --size base

Backbones flexibles (Fase 9)
----------------------------
:class:`TimmViTWrapper` adapta cualquier ViT de :mod:`timm`
(``vit_tiny_patch16_224``, ``vit_small_patch16_224``, ``vit_base_patch16_224``)
a la **misma API estructural** que :class:`Jumbo`, de modo que el
:class:`src.trainer.Trainer`, :class:`src.comparator.CrossViTComparator` y los
scripts de XAI funcionan sin cambios::

    model = build_model("vit_tiny", num_classes=2, pretrained=True)   # timm
    model = build_model("jumbo", size="pico", num_classes=2)          # Jumbo
    model.forward_features(torch.randn(2, 3, 224, 224)).shape         # (2, 1+196, D)

Atributos garantizados por :class:`TimmViTWrapper`: ``.J == 1`` (un único token
``[CLS]`` global), ``.embed_dim``, ``.grid_size`` y ``.forward_features()``
(secuencia ``(B, 1 + n_parches, embed_dim)``). Los ``LayerScale`` y los
``Jumbo Tokens`` siguen siendo exclusivos de :class:`Jumbo`.
"""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.layers import DropPath, Mlp, PatchEmbed, trunc_normal_

try:  # ``safetensors`` es dependencia de timm; se usa para el respaldo de pesos
    from safetensors.torch import load_file as _safetensors_load_file
except ImportError:  # pragma: no cover - entorno sin safetensors
    _safetensors_load_file = None

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Número de clases: 0 = ``af`` (*Anastrepha*), 1 = ``cc`` (*Ceratitis*).
NUM_CLASSES: int = 2

#: Nombres de clase en el orden de ``class_to_idx`` de :mod:`src.dataset`.
CLASS_NAMES: Tuple[str, str] = ("af", "cc")

#: Claves de la cabeza lineal: no se transfieren desde un checkpoint ImageNet-1k.
HEAD_KEYS: Tuple[str, str] = ("head.weight", "head.bias")

#: Tamaño de entrada por defecto (las imágenes ya están a 224x224).
IMAGE_SIZE: int = 224

LOGGER = logging.getLogger(__name__)

#: Tipos auxiliares legibles en las firmas.
DeviceLike = Union[str, torch.device]
ImageSize = Union[int, Tuple[int, int]]


# --------------------------------------------------------------------------- #
# 2. Bloques básicos del ViT (portados de vision_transformer.py)
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    """Atención multi-cabeza con SDPA y ruta de sólo-atención para XAI.

    Parameters
    ----------
    dim:
        Dimensión de los tokens (``embed_dim``).
    num_heads:
        Número de cabezas; debe dividir a ``dim``.
    qkv_bias:
        Si la proyección ``qkv`` lleva sesgo (``True`` en el original).

    Attributes
    ----------
    head_dim : int
        ``dim // num_heads``.
    scale : float
        ``head_dim ** -0.5``, el factor clásico ``1 / sqrt(d_k)``.

    Notes
    -----
    ``forward(..., return_attn=True)`` devuelve los mapas de atención
    ``(B, num_heads, N, N)`` (softmax ya aplicado) **sin** proyectar, igual que
    el repositorio original; :meth:`Jumbo.get_attn` lo usa para las
    visualizaciones de atención previstas en la fase de XAI.
    """

    def __init__(self, dim: int, num_heads: int = 12, qkv_bias: bool = True) -> None:
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, return_attn: bool = False) -> torch.Tensor:
        """Aplica self-attention sobre ``x``.

        Parameters
        ----------
        x:
            Tokens de forma ``(B, N, C)``.
        return_attn:
            Si es ``True`` devuelve las matrices de atención ``(B, H, N, N)`` en
            lugar de los tokens transformados.

        Returns
        -------
        torch.Tensor
            ``(B, N, C)`` si ``return_attn=False``; ``(B, H, N, N)`` en caso
            contrario.
        """
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)

        if return_attn:
            attn = (q * self.scale) @ k.transpose(-2, -1)
            return attn.softmax(dim=-1)

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class LayerScale(nn.Module):
    """Escalado por canal de la salida de un sub-bloque (``gamma * x``).

    Parameters
    ----------
    dim:
        Dimensión de la característica.
    init_values:
        Valor inicial de ``gamma`` (``1e-4`` en el original: estabiliza el
        entrenamiento de ViTs profundos).
    inplace:
        Si es ``True`` multiplica en sitio (``x.mul_``).

    Notes
    -----
    Sólo lo usa :class:`Block`; :class:`JumboBlock` elimina ``ls1``/``ls2`` para
    mantenerse fiel al repositorio Jumbo.
    """

    def __init__(
        self, dim: int, init_values: float = 1e-4, inplace: bool = False
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mul_(self.gamma) if self.inplace else x * self.gamma


# --------------------------------------------------------------------------- #
# 3. Bloque ViT estándar y utilidades de pos_embed
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    """Bloque transformer estándar (pre-norm) del ViT.

    Parameters
    ----------
    dim:
        Dimensión de los tokens.
    num_heads:
        Número de cabezas de la atención.
    mlp_ratio:
        Factor del MLP interno: ``hidden = int(dim * mlp_ratio)``.
    init_values:
        Valor inicial de :class:`LayerScale`.
    drop_path:
        Tasa de *stochastic depth* del bloque.
    mlp_dropout:
        Dropout dentro del MLP (``0.0`` en el original).

    Notes
    -----
    ``forward(x)`` acepta un único argumento posicional para poder usarse dentro
    de un :class:`torch.nn.Sequential`; :class:`JumboBlock` sobreescribe
    ``forward`` con la firma ``(x, shared_jumbo_mlp, return_attn=False)``, y por
    eso :meth:`Jumbo.forward_features` recorre sus bloques con un ``for``.
    """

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
        """Residual + attention y residual + MLP sobre todos los tokens."""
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
    """Re-muestrea un ``pos_embed`` absoluto a otra rejilla de parches.

    Código de ``timm`` (``timm/layers/pos_embed.py``) reproducido en el
    repositorio Jumbo; permite reutilizar los pesos con resoluciones distintas
    de ``img_size``.

    Parameters
    ----------
    posemb:
        Embedding posicional de forma ``(B, old_h * old_w, C)``.
    new_size:
        Rejilla destino ``(new_h, new_w)`` en parches.
    old_size:
        Rejilla origen ``(old_h, old_w)`` en parches.
    interpolation:
        Modo de :func:`torch.nn.functional.interpolate` (``"bicubic"``).
    antialias:
        Antialias del interpolado.

    Returns
    -------
    torch.Tensor
        ``(B, new_h * new_w, C)``; si las rejillas coinciden devuelve la entrada
        sin tocar.
    """
    if new_size[0] == old_size[0] and new_size[1] == old_size[1]:
        return posemb

    posemb = rearrange(posemb, "b (h w) c -> b c h w", h=old_size[0], w=old_size[1])
    posemb = F.interpolate(
        posemb, size=new_size, mode=interpolation, antialias=antialias
    )
    return rearrange(posemb, "b c h w -> b (h w) c")


# --------------------------------------------------------------------------- #
# 4. Vision Transformer base (tokens = [CLS] + parches)
# --------------------------------------------------------------------------- #
class VisionTransformer(nn.Module):
    """Vision Transformer clásico ``base/16`` con token ``[CLS]``.

    Es el backbone del que hereda :class:`Jumbo`. Reproduce ``VisionTransformer``
    de ``referencias_codigo/jumbo/models/vision_transformer.py`` con los valores
    por defecto del tamaño ``base``.

    Parameters
    ----------
    img_size:
        Tamaño de entrada (entero) o par ``(alto, ancho)``.
    patch_size:
        Lado del parche de :class:`timm.layers.PatchEmbed`.
    in_chans:
        Canales de entrada (``3`` para RGB).
    num_classes:
        Salida de la cabeza lineal.
    embed_dim:
        Dimensión de los tokens.
    depth:
        Número de bloques transformer.
    num_heads:
        Cabezas de atención por bloque.
    mlp_ratio:
        Factor del MLP interno.
    block_fn:
        Fábrica de bloques; :class:`Jumbo` inyecta :class:`JumboBlock`.
    drop_path_rate:
        *Stochastic depth* aplicado por igual en todos los bloques.
    mlp_dropout:
        Dropout del MLP (``0.0`` en el original).
    init_values:
        Valor inicial de :class:`LayerScale`.

    Attributes
    ----------
    grid_size : tuple of int
        Parches por dimensión, p. ej. ``(14, 14)`` para 224/16.
    patch_embed : timm.layers.PatchEmbed
        Convolución de parches ``patch_size x patch_size``.
    pos_embed : torch.nn.Parameter
        ``(1, grid_size[0] * grid_size[1], embed_dim)``.
    cls_token : torch.nn.Parameter
        ``(1, 1, embed_dim)``; :class:`Jumbo` lo sustituye por ``jumbo_token``.
    blocks : torch.nn.Sequential
        ``depth`` bloques construidos con ``block_fn``.
    norm : torch.nn.LayerNorm
        Normalización final antes de la cabeza.
    head : torch.nn.Linear
        ``embed_dim -> num_classes``.
    """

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
        self.drop_path_rate = drop_path_rate
        self.mlp_dropout = mlp_dropout
        self.mlp_ratio = mlp_ratio
        self.num_heads = num_heads
        self.depth = depth
        self.init_values = init_values
        self.patch_size = patch_size

        if type(img_size) is int:
            assert img_size % patch_size == 0, "img size be divisible by patch size"
            self.grid_size = (img_size // patch_size, img_size // patch_size)
        elif type(img_size) is tuple and len(img_size) == 2:
            assert img_size[0] % patch_size == 0, "img size be divisible by patch size"
            assert img_size[1] % patch_size == 0, "img size be divisible by patch size"
            self.grid_size = (img_size[0] // patch_size, img_size[1] // patch_size)
        else:
            raise TypeError(
                f"img_size debe ser int o tupla de 2 enteros, se recibió {img_size!r}."
            )

        self.patch_embed = PatchEmbed(
            img_size=None, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )

        num_patches = self.grid_size[0] * self.grid_size[1]
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        dpr = [drop_path_rate for _ in range(depth)]
        self.blocks = nn.Sequential(
            *[
                block_fn(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    init_values=init_values,
                    drop_path=dpr[i],
                    mlp_dropout=mlp_dropout,
                )
                for i in range(depth)
            ]
        )

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

        # Fiel a Jumbo: cabeza a cero y sesgo -log(num_classes) (0.693 para 2 clases).
        torch.nn.init.constant_(self.head.weight, 0)
        torch.nn.init.constant_(self.head.bias, -math.log(num_classes))

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        """Nombres de parámetros excluidos de *weight decay*."""
        return {"pos_embed", "cls_token"}

    def _init_weights(self, m: nn.Module) -> None:
        """Inicialización truncada normal (``std=0.02``) de lineales y LayerNorm."""
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """``patch_embed -> +pos_embed -> concat([CLS]) -> bloques -> norm``."""
        x = self.patch_embed(x)
        x = x + self.pos_embed
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        x = self.blocks(x)
        x = self.norm(x)
        return x

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        """Clasifica usando el token ``[CLS]`` (posición 0)."""
        return self.head(x[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve los *logits* de forma ``(B, num_classes)``."""
        return self.forward_head(self.forward_features(x))


# --------------------------------------------------------------------------- #
# 5. Bloques y modelo Jumbo
# --------------------------------------------------------------------------- #
class JumboBlock(Block):
    """Bloque ViT con un MLP compartido para los ``J`` tokens jumbo.

    Hereda de :class:`Block` (``norm1`` + atención + ``drop_path1`` y ``norm2`` +
    ``mlp`` + ``drop_path2``) y aplica las modificaciones del plan (4.2):

    1. Elimina ``ls1``/``ls2`` (:class:`LayerScale`), igual que ``jumbo.py``.
    2. Añade ``norm3``, un ``LayerNorm`` de tamaño ``J * dim``, que normaliza los
       ``J`` tokens jumbo **ya aplanados**.
    3. Añade ``drop_path3`` para el residual del MLP compartido.

    Parameters
    ----------
    J:
        Número de tokens jumbo.
    dim:
        Dimensión de cada token (``embed_dim``).
    num_heads, mlp_ratio, init_values, drop_path, mlp_dropout:
        Igual que en :class:`Block`.

    Notes
    -----
    El MLP jumbo **no** se guarda en el bloque: se recibe en ``forward`` como
    ``shared_jumbo_mlp``, de modo que los ``depth`` bloques comparten un único
    juego de pesos (plan 4.2).
    """

    def __init__(
        self,
        J: int,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        init_values: float = 1e-4,
        drop_path: float = 0.1,
        mlp_dropout: float = 0.0,
    ) -> None:
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            init_values=init_values,
            drop_path=drop_path,
            mlp_dropout=mlp_dropout,
        )
        self.J = J
        self.jumbo_dim = int(J * dim)
        self.norm3 = nn.LayerNorm(self.jumbo_dim)
        self.drop_path3 = DropPath(drop_path)
        # El bloque Jumbo no escala con LayerScale (fiel a jumbo.py).
        del self.ls1
        del self.ls2

    def forward(
        self,
        x: torch.Tensor,
        shared_jumbo_mlp: nn.Module,
        return_attn: bool = False,
    ) -> torch.Tensor:
        """Atención total + MLP compartido (jumbo) + MLP normal (parches).

        Parameters
        ----------
        x:
            Tokens ``(B, J + num_patches, dim)`` con los jumbo al principio.
        shared_jumbo_mlp:
            MLP compartido ``J * dim -> 4 * J * dim -> J * dim``.
        return_attn:
            Si es ``True`` devuelve sólo los mapas de atención del bloque
            ``(B, H, N, N)`` (ruta XAI de :meth:`Jumbo.get_attn`).

        Returns
        -------
        torch.Tensor
            Tokens reordenados igual que la entrada: ``[jumbo, parches]``.
        """
        if return_attn:
            return self.attn(self.norm1(x), return_attn=True)

        # (1) Atención sobre todos los tokens (jumbo + parches).
        x = x + self.drop_path1(self.attn(self.norm1(x)))

        # (2) Sólo los J tokens jumbo pasan por el MLP compartido (J*dim -> J*dim).
        x_jumbo = rearrange(x[:, : self.J, :], "b l d -> b (l d)")
        x_jumbo = x_jumbo + self.drop_path3(shared_jumbo_mlp(self.norm3(x_jumbo)))

        # (3) Sólo los parches pasan por el MLP normal del bloque.
        x_patches = x[:, self.J :, :]
        x_patches = x_patches + self.drop_path2(self.mlp(self.norm2(x_patches)))

        # (4) Se recombinan en el orden original [jumbo, parches].
        x_jumbo = rearrange(x_jumbo, "b (l d) -> b l d", d=x_patches.shape[-1])
        return torch.cat([x_jumbo, x_patches], dim=1)


class Jumbo(VisionTransformer):
    """Jumbo ViT: ``J`` tokens jumbo en lugar del token ``[CLS]``.

    Adaptación de ``Jumbo`` de ``referencias_codigo/jumbo/models/jumbo.py`` con
    los cambios del plan (4.1–4.5):

    * ``jumbo_token`` de forma ``(1, J, embed_dim)`` sustituye a ``cls_token``
      (que se elimina, por lo que no aparece en ``state_dict()``);
    * ``jumbo_mlp`` es **un único** ``Mlp(J*d -> 4*J*d -> J*d)`` de nivel
      superior, compartido por todos los :class:`JumboBlock`;
    * ``head`` pasa a ser ``Linear(embed_dim + J * embed_dim, num_classes)``
      (``3072 -> 2`` en ``base``);
    * el modelo **no** se mueve a ningún dispositivo salvo que se pase
      ``device`` explícitamente.

    Parameters
    ----------
    J:
        Número de tokens jumbo (``3`` en ``base``).
    device:
        Dispositivo destino opcional (``None`` = dejarlo donde se cree, CPU).
    **kwargs:
        Resto de hiperparámetros de :class:`VisionTransformer`
        (``img_size``, ``patch_size``, ``num_classes``, ``embed_dim``,
        ``depth``, ``num_heads``, ``mlp_ratio``, ``drop_path_rate``,
        ``mlp_dropout``, ``init_values``). ``block_fn`` lo fija esta clase.

    Attributes
    ----------
    J, jumbo_dim : int
        Número de tokens jumbo y ``J * embed_dim``.
    jumbo_token : torch.nn.Parameter
        ``(1, J, embed_dim)``, inicializado ``trunc_normal(std=0.02)``.
    jumbo_mlp : timm.layers.Mlp
        MLP compartido por los ``depth`` bloques.
    """

    def __init__(
        self, J: int = 3, device: Optional[DeviceLike] = None, **kwargs: Any
    ) -> None:
        def custom_block_fn(**block_kwargs: Any) -> JumboBlock:
            return JumboBlock(J, **block_kwargs)

        kwargs["block_fn"] = custom_block_fn
        super().__init__(**kwargs)

        self.device = device
        self.J = J
        self.jumbo_dim = int(J * self.embed_dim)

        # 4.1: fuera el token [CLS] único; dentro J tokens jumbo.
        del self.cls_token
        self.jumbo_token = nn.Parameter(torch.zeros(1, J, self.embed_dim))

        # 4.3: cabeza sobre [jumbo aplanado (J*d); media de parches (d)].
        self.head = nn.Linear(self.embed_dim + self.jumbo_dim, self.num_classes)
        self.norm = nn.LayerNorm(self.embed_dim)

        # 4.2: un único MLP compartido para los J tokens de todos los bloques.
        self.jumbo_mlp = Mlp(
            in_features=self.jumbo_dim,
            hidden_features=int(self.jumbo_dim * 4),
            act_layer=nn.GELU,
            drop=0.0,
        )

        # 4.4: sólo se mueve a dispositivo si el llamador lo pide.
        if device is not None:
            self.to(device)

        trunc_normal_(self.jumbo_token, std=0.02)
        self.apply(self._init_weights)
        torch.nn.init.constant_(self.head.weight, 0)
        torch.nn.init.constant_(self.head.bias, -math.log(self.num_classes))

    @torch.jit.ignore
    def no_weight_decay(self) -> set:
        """4.5: no existe ``cls_token``; se protege ``jumbo_token``."""
        return {"pos_embed", "jumbo_token"}

    def set_pos_embed(self, grid_size: ImageSize) -> None:
        """Re-muestrea ``pos_embed`` a otra rejilla de parches.

        Parameters
        ----------
        grid_size:
            Rejilla destino: ``int`` (cuadrada) o ``(h, w)`` en parches. Se
            actualiza ``self.grid_size`` para que :meth:`get_attn` reconstruya
            bien la rejilla.
        """
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)

        new_position_embeddings = resample_abs_pos_embed(
            posemb=self.pos_embed.data,
            new_size=grid_size,
            old_size=self.grid_size,
        )

        device = self.pos_embed.device
        self.pos_embed = nn.Parameter(new_position_embeddings.to(device))
        self.grid_size = grid_size

    def get_attn(self, img: torch.Tensor) -> torch.Tensor:
        """Atención media de los ``J`` tokens jumbo sobre los parches.

        Usa el último bloque en modo ``return_attn=True`` y promedia cabezas y
        tokens jumbo, devolviendo un mapa ``(B, h, w)`` listo para visualizar
        (fase de XAI).

        Parameters
        ----------
        img:
            Lote de imágenes ``(B, 3, H, W)``.
        """
        x = self.patch_embed(img)
        x = x + self.pos_embed

        x = torch.cat([self.jumbo_token.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks[:-1]:
            x = block(x, self.jumbo_mlp)

        attn = self.blocks[-1](x, self.jumbo_mlp, return_attn=True)  # (B, H, N, N)
        jumbo_attn = attn[:, :, : self.J, self.J :].mean(dim=(1, 2))  # (B, num_patches)
        return rearrange(
            jumbo_attn,
            "b (h w) -> b h w",
            h=self.grid_size[0],
            w=self.grid_size[1],
        )

    def forward_features(self, img: torch.Tensor) -> torch.Tensor:
        """``patch_embed -> +pos_embed -> concat(jumbo) -> bloques -> norm``.

        Returns
        -------
        torch.Tensor
            ``(B, J + num_patches, embed_dim)``.
        """
        x = self.patch_embed(img)
        x = x + self.pos_embed

        x = torch.cat([self.jumbo_token.expand(x.shape[0], -1, -1), x], dim=1)
        for block in self.blocks:
            x = block(x, self.jumbo_mlp)

        return self.norm(x)

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        """``head(cat([jumbo aplanado, media de parches]))`` -> ``(B, num_classes)``."""
        x_jumbo = rearrange(x[:, : self.J, :], "b l d -> b (l d)")  # (B, J*dim)
        x_patches = x[:, self.J :, :].mean(dim=1)  # (B, dim)
        return self.head(torch.cat([x_jumbo, x_patches], dim=-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Devuelve los *logits* de forma ``(B, num_classes)``."""
        return self.forward_head(self.forward_features(x))


# --------------------------------------------------------------------------- #
# 6. Configuraciones por tamaño y factoría
# --------------------------------------------------------------------------- #
#: ``embed_dim``, ``num_heads`` y ``J`` de cada tamaño (``configs.py`` original).
_SIZE_SPECS: Dict[str, Tuple[int, int, int]] = {
    "pico": (96, 3, 6),
    "nano": (128, 4, 6),
    "tiny": (192, 3, 6),
    "small": (384, 6, 6),
    "base": (768, 12, 3),
}

#: Hiperparámetros completos por tamaño. Todos comparten ``img_size=224``,
#: ``patch_size=16``, ``depth=12``, ``mlp_ratio=4.0`` y *stochastic depth* 0.1.
#: ``num_classes`` no se incluye aquí: lo fija :func:`get_jumbo_config`.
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


def get_jumbo_config(
    size: str = "base", num_classes: int = NUM_CLASSES
) -> Dict[str, Any]:
    """Configuración completa de un tamaño de Jumbo, ya con ``num_classes``.

    Parameters
    ----------
    size:
        ``"pico"``, ``"nano"``, ``"tiny"``, ``"small"`` o ``"base"``.
    num_classes:
        Clases de la cabeza (``2`` = ``af``/``cc``).

    Returns
    -------
    dict
        Copia de ``JUMBO_CONFIGS[size]`` más la clave ``"num_classes"``.

    Raises
    ------
    ValueError
        Si ``size`` no existe.

    Examples
    --------
    >>> cfg = get_jumbo_config("base", num_classes=2)
    >>> cfg["embed_dim"], cfg["J"], cfg["num_classes"]
    (768, 3, 2)
    """
    try:
        config = JUMBO_CONFIGS[size]
    except KeyError:
        raise ValueError(
            f"Tamaño Jumbo desconocido: {size!r}. Opciones: {sorted(JUMBO_CONFIGS)}."
        ) from None
    return {**config, "num_classes": int(num_classes)}


def load_pretrained_weights(model: Jumbo, pretrained_path: Union[str, Path]) -> Jumbo:
    """Carga un checkpoint Jumbo preentrenado descartando la cabeza (plan 4.6).

    Se transfieren ``patch_embed``, ``pos_embed``, ``jumbo_token``,
    ``jumbo_mlp``, ``blocks.*`` y ``norm``; ``head.weight``/``head.bias`` se
    ignoran porque el checkpoint tiene 1000 clases y aquí hay 2.

    Parameters
    ----------
    model:
        Instancia de :class:`Jumbo` destino (se modifica en sitio).
    pretrained_path:
        Ruta del ``state_dict`` (p. ej. ``jumbo_base.pth``).

    Returns
    -------
    Jumbo
        El mismo modelo, para poder encadenar llamadas.

    Raises
    ------
    FileNotFoundError
        Si la ruta no existe.
    RuntimeError
        Si el checkpoint no encaja con la arquitectura (faltan o sobran claves
        distintas de la cabeza).
    """
    path = Path(pretrained_path)
    if not path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint preentrenado: '{path}'.")

    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    for key in HEAD_KEYS:
        state_dict.pop(key, None)

    incompatible = model.load_state_dict(state_dict, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    missing = [key for key in incompatible.missing_keys if key not in HEAD_KEYS]
    if unexpected or missing:
        raise RuntimeError(
            f"Checkpoint incompatible en '{path}': "
            f"faltan={missing}, sobran={unexpected}."
        )

    LOGGER.info("Pesos preentrenados cargados desde %s (head reinicializada).", path)
    return model


def build_jumbo(
    size: str = "base",
    num_classes: int = NUM_CLASSES,
    pretrained_path: Optional[Union[str, Path]] = None,
    device: Optional[DeviceLike] = None,
    **overrides: Any,
) -> Jumbo:
    """Factoría del modelo Jumbo para clasificación binaria.

    Parameters
    ----------
    size:
        Tamaño de :data:`JUMBO_CONFIGS` (``"base"`` por defecto).
    num_classes:
        Número de clases de salida (``2``: ``af``=0, ``cc``=1).
    pretrained_path:
        Checkpoint opcional (ImageNet-1k); se carga todo menos la cabeza.
    device:
        Dispositivo destino; ``None`` deja el modelo en CPU (plan 4.4).
    **overrides:
        Sobrescrituras puntuales de la configuración (p. ej. ``depth=6``,
        ``drop_path_rate=0.0``).

    Returns
    -------
    Jumbo
        Modelo listo para ``forward``: ``(B, 3, 224, 224) -> (B, num_classes)``.

    Raises
    ------
    ValueError
        Si ``size`` o alguna clave de ``overrides`` no es válida.

    Examples
    --------
    >>> import torch
    >>> model = build_jumbo("base", num_classes=2)
    >>> model(torch.randn(1, 3, 224, 224)).shape
    torch.Size([1, 2])
    """
    config = get_jumbo_config(size, num_classes=num_classes)

    unknown = sorted(set(overrides) - set(config))
    if unknown:
        raise ValueError(
            f"Overrides desconocidos para el tamaño {size!r}: {unknown}. "
            f"Claves válidas: {sorted(config)}."
        )
    config.update(overrides)

    num_classes = int(config.pop("num_classes"))
    J = int(config.pop("J"))

    model = Jumbo(J=J, device=device, num_classes=num_classes, **config)
    LOGGER.info(
        "Jumbo-%s construido: J=%d | embed_dim=%d | head=%d->%d | device=%s",
        size,
        J,
        model.embed_dim,
        model.head.in_features,
        model.head.out_features,
        device,
    )

    if pretrained_path is not None:
        load_pretrained_weights(model, pretrained_path)

    return model


# --------------------------------------------------------------------------- #
# 7. Backbones timm (Fase 9): adaptador con la API estructural de Jumbo
# --------------------------------------------------------------------------- #
#: Alias de ``--arch`` -> nombre de modelo en el registro de :mod:`timm`.
#: Todos son ViT ``224x224`` con ``patch_size=16`` (14x14 = 196 parches).
TIMM_ARCH_ALIASES: Dict[str, str] = {
    "vit_tiny": "vit_tiny_patch16_224",
    "vit_tiny_patch16_224": "vit_tiny_patch16_224",
    "vit_small": "vit_small_patch16_224",
    "vit_small_patch16_224": "vit_small_patch16_224",
    "vit_base": "vit_base_patch16_224",
    "vit_base_patch16_224": "vit_base_patch16_224",
}

#: Arquitecturas aceptadas por :func:`build_model` (``--arch`` en la CLI).
VALID_ARCHS: Tuple[str, ...] = ("jumbo",) + tuple(sorted(TIMM_ARCH_ALIASES))


def _resolve_timm_name(arch: str) -> str:
    """Traduce un alias de ``--arch`` al nombre canónico de :mod:`timm`.

    Parameters
    ----------
    arch:
        ``"vit_tiny"``, ``"vit_small"``, ``"vit_base"`` o el nombre completo de
        timm (``"vit_tiny_patch16_224"``, ...). Sin distinción de mayúsculas.

    Returns
    -------
    str
        Nombre del modelo en el registro de timm.

    Raises
    ------
    ValueError
        Si el alias no está en :data:`TIMM_ARCH_ALIASES`.

    Examples
    --------
    >>> _resolve_timm_name("vit_tiny")
    'vit_tiny_patch16_224'
    """
    key = str(arch).strip().lower()
    if key == "jumbo":
        raise ValueError("'jumbo' no es un backbone timm: use :func:`build_jumbo`.")
    if key not in TIMM_ARCH_ALIASES:
        hint = ""
        try:  # el modelo puede existir en timm pero no ser un ViT con [CLS]
            if timm.is_model(key):
                hint = (
                    " Ese modelo existe en timm pero no es un ViT con token "
                    "[CLS]: el adaptador exige 'patch_embed' y un único token "
                    "prefijo (las CNN quedan para una fase posterior)."
                )
        except Exception:  # noqa: BLE001 - el registro de timm es opcional aquí
            hint = ""
        raise ValueError(
            f"Backbone timm desconocido: {arch!r}. "
            f"Opciones: {sorted(TIMM_ARCH_ALIASES)}.{hint}"
        )
    return TIMM_ARCH_ALIASES[key]


def _download_timm_pretrained_weights(model: nn.Module, model_name: str) -> bool:
    """Respaldo de ``pretrained=True`` sin depender del cliente ``huggingface_hub``.

    ``timm`` carga los pesos ImageNet-1k a través de ``huggingface_hub``; si el
    cliente no está instalado o su API es incompatible con la versión de timm
    (p. ej. ``huggingface_hub`` 2.x con timm 1.0.x) ese camino lanza
    ``RuntimeError``. Aquí se descarga el fichero publicado en el Hub
    (``model.safetensors`` o ``pytorch_model.bin``) con
    :func:`torch.hub.download_url_to_file` y se copian sólo los tensores con
    nombre y forma compatibles (la cabeza ``head`` se reinicializa).

    Parameters
    ----------
    model:
        Modelo timm ya construido **sin** pesos preentrenados.
    model_name:
        Nombre canónico del modelo en timm (p. ej. ``"vit_tiny_patch16_224"``).

    Returns
    -------
    bool
        ``True`` si se cargaron pesos compatibles; ``False`` si no fue posible
        (sin red, sin ``hf_hub_id`` o sin tensores compatibles).
    """
    try:
        cfg = timm.get_pretrained_cfg(model_name)
    except Exception as exc:  # noqa: BLE001 - degradar a entrenamiento desde cero
        LOGGER.warning("Sin configuración preentrenada para '%s': %s", model_name, exc)
        return False

    hf_hub_id = getattr(cfg, "hf_hub_id", None)
    if not hf_hub_id:
        LOGGER.warning("'%s' no publica pesos en el Hub (hf_hub_id vacío).", model_name)
        return False

    filename = getattr(cfg, "hf_hub_filename", None) or "model.safetensors"
    url = f"https://huggingface.co/{hf_hub_id}/resolve/main/{filename}"
    cache = (
        Path(torch.hub.get_dir())
        / "checkpoints"
        / f"{hf_hub_id.replace('/', '--')}--{filename}"
    )

    try:
        if not cache.is_file():
            cache.parent.mkdir(parents=True, exist_ok=True)
            LOGGER.info("Descargando pesos preentrenados: %s", url)
            torch.hub.download_url_to_file(url, str(cache), progress=False)
        if cache.suffix == ".safetensors":
            if _safetensors_load_file is None:
                LOGGER.warning("safetensors no instalado: no se puede leer %s.", cache)
                return False
            state_dict = _safetensors_load_file(str(cache), device="cpu")
        else:
            state_dict = torch.load(cache, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - degradar a entrenamiento desde cero
        LOGGER.warning("No se pudieron descargar pesos preentrenados: %s", exc)
        return False

    own = model.state_dict()
    compatible = {
        key: value
        for key, value in state_dict.items()
        if key in own and tuple(own[key].shape) == tuple(value.shape)
    }
    if not compatible:
        LOGGER.warning("Ningún tensor de '%s' es compatible con el modelo.", cache.name)
        return False

    incompatible = model.load_state_dict(compatible, strict=False)
    LOGGER.info(
        "Pesos preentrenados '%s': %d/%d tensores copiados | reinicializados=%s",
        model_name,
        len(compatible),
        len(own),
        list(incompatible.missing_keys),
    )
    return True


def _create_timm_backbone(
    model_name: str, pretrained: bool, num_classes: int
) -> Tuple[nn.Module, bool]:
    """Crea el backbone timm y devuelve ``(modelo, pesos_preentrenados_cargados)``.

    Orden de intentos con ``pretrained=True``:

    1. ``timm.create_model(..., pretrained=True)`` (camino oficial vía Hub).
    2. Descarga directa del fichero publicado en el Hub
       (:func:`_download_timm_pretrained_weights`), útil cuando el cliente
       ``huggingface_hub`` no es compatible con la versión de timm instalada.
    3. Inicialización aleatoria, avisando por ``logging`` (nunca en silencio: el
       ``bool`` devuelto indica si realmente se cargaron pesos).

    Parameters
    ----------
    model_name:
        Nombre canónico de timm.
    pretrained:
        Si ``True``, intenta cargar los pesos ImageNet-1k.
    num_classes:
        Clases de la cabeza nueva (``2`` = ``af``/``cc``).

    Returns
    -------
    tuple
        ``(modelo, pretrained_efectivo)``.
    """
    if not pretrained:
        model = timm.create_model(
            model_name, pretrained=False, num_classes=num_classes
        )
        return model, False

    try:
        model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)
        LOGGER.info("Pesos ImageNet-1k de '%s' cargados vía timm/Hub.", model_name)
        return model, True
    except Exception as exc:  # noqa: BLE001 - se intenta el respaldo manual
        LOGGER.warning(
            "timm no pudo cargar los pesos de '%s' (%s: %s); se intenta la "
            "descarga directa desde el Hub.",
            model_name,
            type(exc).__name__,
            exc,
        )

    model = timm.create_model(model_name, pretrained=False, num_classes=num_classes)
    if _download_timm_pretrained_weights(model, model_name):
        return model, True

    LOGGER.warning(
        "Se entrena '%s' DESDE CERO (sin pesos ImageNet): revise la instalación "
        "de 'huggingface_hub' o la conexión al Hub.",
        model_name,
    )
    return model, False


class TimmViTWrapper(nn.Module):
    """Adaptador de ViT de :mod:`timm` con la API estructural de :class:`Jumbo`.

    Envuelve un Vision Transformer estándar de ``timm``
    (``vit_tiny_patch16_224``, ``vit_small_patch16_224``, ``vit_base_patch16_224``,
    ...) para que exponga los mismos atributos y métodos que :class:`Jumbo` y
    pueda usarse **sin cambios** en :class:`src.trainer.Trainer`,
    :class:`src.comparator.CrossViTComparator` y los scripts de XAI:

    =======================  =================================================
    Atributo / método        Valor en el adaptador
    =======================  =================================================
    ``.J``                   ``1`` (un único token ``[CLS]`` global)
    ``.embed_dim``           ``model.embed_dim``
    ``.grid_size``           ``model.patch_embed.grid_size`` (``(14, 14)``)
    ``.forward_features(x)`` secuencia ``(B, 1 + n_parches, embed_dim)``
    ``.forward(x)``          ``logits`` ``(B, num_classes)``
    ``.no_weight_decay()``   ``pos_embed``/``cls_token`` con prefijo ``model.``
    =======================  =================================================

    Diferencias con :class:`Jumbo`
    ------------------------------
    * ``J = 1``: no hay *Jumbo Tokens* ni MLP compartido, sólo el token ``[CLS]``
      de la cabeza estándar (``global_pool="token"``).
    * No implementa :meth:`Jumbo.get_attn` (el mapa de atención por parche sigue
      siendo específico de Jumbo) ni :meth:`Jumbo.set_pos_embed`.

    Parameters
    ----------
    model_name:
        Alias de :data:`TIMM_ARCH_ALIASES` (``"vit_tiny"``, ``"vit_small"``,
        ``"vit_base"``) o nombre completo de timm.
    pretrained:
        Carga los pesos ImageNet-1k (``True``) o entrena desde cero (``False``).
        Si la descarga falla se avisa por ``logging`` y se continúa desde cero;
        el atributo homónimo refleja lo que realmente ocurrió.
    num_classes:
        Clases de la cabeza nueva (``2``: ``af``=0, ``cc``=1).
    device:
        Dispositivo destino; ``None`` deja el modelo en CPU.

    Attributes
    ----------
    model:
        El ViT de timm (``model.blocks``, ``model.patch_embed``, ``model.head``).
    model_name, num_classes, pretrained, J, embed_dim, grid_size:
        Metadatos estructurales unificados con :class:`Jumbo`.

    Raises
    ------
    ValueError
        Si el alias no existe o si el modelo no tiene exactamente un token
        prefijo (``[CLS]``), porque ``J = 1`` asume esa estructura.

    Examples
    --------
    >>> wrapper = TimmViTWrapper("vit_tiny", pretrained=False, num_classes=2)
    >>> wrapper.J, wrapper.embed_dim, wrapper.grid_size
    (1, 192, (14, 14))
    >>> wrapper.forward_features(torch.randn(2, 3, 224, 224)).shape
    torch.Size([2, 197, 192])
    """

    def __init__(
        self,
        model_name: str,
        pretrained: bool = True,
        num_classes: int = NUM_CLASSES,
        device: Optional[DeviceLike] = None,
    ) -> None:
        super().__init__()
        self.model_name: str = _resolve_timm_name(model_name)
        self.num_classes: int = int(num_classes)
        self.model, self.pretrained = _create_timm_backbone(
            self.model_name, bool(pretrained), self.num_classes
        )

        self.J: int = 1  # un único token [CLS] global
        self.embed_dim: int = int(getattr(self.model, "embed_dim"))
        patch_embed = getattr(self.model, "patch_embed", None)
        grid = getattr(patch_embed, "grid_size", None)
        fallback_grid = (IMAGE_SIZE // 16, IMAGE_SIZE // 16)
        self.grid_size: Tuple[int, int] = (
            tuple(int(g) for g in grid) if grid else fallback_grid
        )

        num_prefix = int(getattr(self.model, "num_prefix_tokens", self.J))
        if num_prefix != self.J:
            raise ValueError(
                f"'{self.model_name}' genera {num_prefix} tokens prefijo y el "
                f"adaptador asume J={self.J} (sólo [CLS]). Use un ViT con "
                "class_token y global_pool='token'."
            )

        if device is not None:
            self.to(device)

        LOGGER.info(
            "TimmViTWrapper construido: %s | J=%d | embed_dim=%d | grid=%s | "
            "num_classes=%d | pretrained=%s | device=%s",
            self.model_name,
            self.J,
            self.embed_dim,
            self.grid_size,
            self.num_classes,
            self.pretrained,
            device,
        )

    @property
    def num_patches(self) -> int:
        """Número de parches (``grid_size[0] * grid_size[1]``)."""
        return int(self.grid_size[0] * self.grid_size[1])

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Secuencia completa de tokens ``(B, 1 + n_parches, embed_dim)``.

        Incluye el token ``[CLS]`` en la posición ``0`` y los parches después: la
        misma estructura que devuelve :meth:`Jumbo.forward_features` con ``J=1``.
        """
        return self.model.forward_features(x)

    def forward_head(self, x: torch.Tensor) -> torch.Tensor:
        """Cabeza de clasificación a partir de la secuencia de tokens."""
        return self.model.forward_head(x)

    def no_weight_decay(self) -> set:
        """Nombres sin *weight decay*, con el prefijo ``model.`` del módulo.

        :func:`src.trainer.build_optimizer` compara estos nombres con
        ``named_parameters()``; al anidar el ViT en ``self.model`` hay que
        reetiquetarlos (``pos_embed`` -> ``model.pos_embed``). Además se filtran
        los que timm declara pero este modelo no tiene (``dist_token`` en los ViT
        sin *distillation token*), para que el conjunto sea exacto.
        """
        inner = (
            self.model.no_weight_decay()
            if hasattr(self.model, "no_weight_decay")
            else set()
        )
        candidates = {f"model.{name}" for name in inner}
        own = {name for name, _ in self.named_parameters()}
        return candidates & own

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits ``(B, num_classes)``."""
        return self.model(x)

    def __repr__(self) -> str:  # pragma: no cover - sólo legibilidad del log
        return (
            f"{self.__class__.__name__}(model_name={self.model_name!r}, "
            f"pretrained={self.pretrained}, num_classes={self.num_classes}, "
            f"J={self.J}, embed_dim={self.embed_dim}, grid_size={self.grid_size})"
        )


def build_model(
    arch: str = "jumbo",
    num_classes: int = NUM_CLASSES,
    size: str = "base",
    pretrained: bool = False,
    pretrained_path: Optional[Union[str, Path]] = None,
    device: Optional[DeviceLike] = None,
    **overrides: Any,
) -> nn.Module:
    """Factoría unificada de backbones: Jumbo o cualquier ViT de ``timm``.

    Parameters
    ----------
    arch:
        ``"jumbo"`` (por defecto) o un alias de :data:`TIMM_ARCH_ALIASES`
        (``"vit_tiny"``, ``"vit_small"``, ``"vit_base"`` y sus nombres completos).
        Ver :data:`VALID_ARCHS`.
    num_classes:
        Clases de salida (``2``: ``af``=0, ``cc``=1).
    size:
        Tamaño Jumbo (``"pico"``...``"base"``). **Sólo** se usa con
        ``arch="jumbo"``; se ignora para los backbones timm.
    pretrained:
        Sólo para timm: carga los pesos ImageNet-1k del Hub.
    pretrained_path:
        Sólo para Jumbo: checkpoint ``.pth`` del que transferir todo salvo la
        cabeza (plan 4.6).
    device:
        Dispositivo destino; ``None`` deja el modelo en CPU.
    **overrides:
        Sólo para Jumbo: sobrescrituras de :data:`JUMBO_CONFIGS`
        (``depth``, ``drop_path_rate``, ...).

    Returns
    -------
    torch.nn.Module
        :class:`Jumbo` o :class:`TimmViTWrapper`; ambos exponen ``.J``,
        ``.embed_dim``, ``.grid_size``, ``forward_features()``, ``forward()`` y
        ``no_weight_decay()``.

    Raises
    ------
    ValueError
        Si ``arch`` no es válido, si se combina ``pretrained_path`` con un
        backbone timm o si se pasan ``overrides`` a un backbone timm.

    Examples
    --------
    >>> build_model("vit_tiny", num_classes=2).forward_features(
    ...     torch.randn(1, 3, 224, 224)
    ... ).shape
    torch.Size([1, 197, 192])
    >>> build_model("jumbo", size="pico").J
    6
    """
    key = str(arch).strip().lower()

    if key == "jumbo":
        return build_jumbo(
            size=size,
            num_classes=num_classes,
            pretrained_path=pretrained_path,
            device=device,
            **overrides,
        )

    if key not in TIMM_ARCH_ALIASES:
        raise ValueError(
            f"Arquitectura desconocida: {arch!r}. Opciones: {list(VALID_ARCHS)}."
        )
    if pretrained_path is not None:
        raise ValueError(
            "pretrained_path sólo se admite con arch='jumbo' (checkpoints Jumbo). "
            "Para backbones timm use pretrained=True."
        )
    if overrides:
        raise ValueError(
            f"Los backbones timm no aceptan sobrescrituras de configuración: "
            f"{sorted(overrides)}."
        )

    model = TimmViTWrapper(
        key, pretrained=pretrained, num_classes=num_classes, device=device
    )
    LOGGER.info(
        "Backbone timm listo: %s | J=%d | embed_dim=%d | grid=%s | %s",
        model.model_name,
        model.J,
        model.embed_dim,
        model.grid_size,
        _parameter_report(model),
    )
    return model


# --------------------------------------------------------------------------- #
# 8. Smoke-test de validación (plan_fase2.md, sección 7)
# --------------------------------------------------------------------------- #
def _parameter_report(model: nn.Module) -> str:
    """Resumen legible del número de parámetros (total y entrenables)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"parámetros={total:,} (entrenables={trainable:,})"


def run_smoke_test(
    size: str = "base",
    num_classes: int = NUM_CLASSES,
    batch_size: int = 2,
    seed: int = 0,
    check_backward: bool = True,
    check_attn: bool = True,
    pretrained_path: Optional[str] = None,
    device: Optional[DeviceLike] = None,
) -> Jumbo:
    """Valida la arquitectura Jumbo con los chequeos de la sección 7 del plan.

    1. ``build_jumbo(size, num_classes=2)`` con ``head`` de ``3072 -> 2`` en ``base``.
    2. ``forward`` de ``(B, 3, 224, 224)`` devuelve *logits* ``(B, 2)``.
    3. ``jumbo_token`` es ``(1, J, embed_dim)`` y no existe ``cls_token``.
    4. ``jumbo_mlp`` es un único módulo compartido de ``J*embed_dim`` entradas.
    5. El grafo es diferenciable y ningún gradiente es ``NaN``/``inf``.
    6. ``get_attn`` (ruta XAI) devuelve un mapa ``(B, 14, 14)``.

    Parameters
    ----------
    size:
        Tamaño Jumbo a construir (``"base"``).
    num_classes:
        Clases de salida (``2``).
    batch_size:
        Tamaño del lote sintético del ``forward``.
    seed:
        Semilla para reproducibilidad de la entrada aleatoria.
    check_backward:
        Si se ejecuta ``logits.sum().backward()`` y se revisan los gradientes.
    check_attn:
        Si se ejecuta la ruta XAI (:meth:`Jumbo.get_attn`).
    pretrained_path:
        Checkpoint opcional para probar la carga de pesos (plan 4.6).
    device:
        Dispositivo destino (``None`` = CPU).

    Returns
    -------
    Jumbo
        El modelo construido (útil para inspecciones posteriores).

    Raises
    ------
    AssertionError
        Si algún chequeo falla.
    """
    torch.manual_seed(seed)
    config = get_jumbo_config(size, num_classes=num_classes)
    embed_dim = int(config["embed_dim"])
    J = int(config["J"])
    jumbo_dim = J * embed_dim
    patch_size = int(config["patch_size"])
    img_size = int(config["img_size"])
    num_patches = (img_size // patch_size) ** 2

    print(f"\n=== 1. Construcción (Jumbo-{size}) ===")
    model = build_jumbo(
        size,
        num_classes=num_classes,
        pretrained_path=pretrained_path,
        device=device,
    )
    model.eval()
    model_device = next(model.parameters()).device
    print(f"  {model.__class__.__name__} | {_parameter_report(model)}")
    print(
        f"  embed_dim={model.embed_dim} | depth={model.depth} | "
        f"num_heads={model.num_heads} | J={model.J} | jumbo_dim={model.jumbo_dim}"
    )
    print(
        f"  grid_size={model.grid_size} -> {num_patches} parches | "
        f"device={model_device}"
    )
    assert model.embed_dim == embed_dim, model.embed_dim
    assert model.depth == int(config["depth"]), model.depth
    assert model.J == J, model.J
    assert model.num_classes == num_classes, model.num_classes
    assert len(model.blocks) == int(config["depth"]), len(model.blocks)

    print("\n=== 2. Cabeza de clasificación ===")
    print(
        f"  head = Linear({model.head.in_features} -> {model.head.out_features}) | "
        f"bias={float(model.head.bias[0]):.4f}"
    )
    assert model.head.out_features == num_classes, model.head.out_features
    assert model.head.in_features == embed_dim + jumbo_dim, model.head.in_features
    if size == "base":  # plan 4.3: 768 + 3 * 768 = 3072
        assert model.head.in_features == 3072, model.head.in_features
    expected_bias = torch.full((num_classes,), -math.log(num_classes))
    assert torch.allclose(model.head.bias, expected_bias), model.head.bias

    print("\n=== 3. Tokens jumbo (sin cls_token) ===")
    print(
        f"  jumbo_token={tuple(model.jumbo_token.shape)} | "
        f"pos_embed={tuple(model.pos_embed.shape)}"
    )
    assert tuple(model.jumbo_token.shape) == (1, J, embed_dim), model.jumbo_token.shape
    assert tuple(model.pos_embed.shape) == (1, num_patches, embed_dim), (
        model.pos_embed.shape
    )
    cls_keys = [key for key in model.state_dict() if "cls_token" in key]
    assert not cls_keys, cls_keys
    assert not hasattr(model, "cls_token"), "Jumbo no debe exponer cls_token"
    assert model.no_weight_decay() == {"pos_embed", "jumbo_token"}, (
        model.no_weight_decay()
    )

    print("\n=== 4. MLP compartido ===")
    shared = [name for name, _ in model.named_modules() if name.endswith("jumbo_mlp")]
    in_blocks = [
        name for name, _ in model.blocks.named_modules() if "jumbo_mlp" in name
    ]
    print(
        f"  módulos jumbo_mlp={shared} | dentro de blocks={in_blocks} | "
        f"fc1={tuple(model.jumbo_mlp.fc1.weight.shape)}"
    )
    assert shared == ["jumbo_mlp"], shared
    assert not in_blocks, in_blocks
    assert model.jumbo_mlp.fc1.in_features == jumbo_dim, model.jumbo_mlp.fc1.in_features
    assert model.jumbo_mlp.fc1.out_features == 4 * jumbo_dim, (
        model.jumbo_mlp.fc1.out_features
    )
    for name, block in model.blocks.named_children():
        assert isinstance(block, JumboBlock), (name, type(block))
        assert not hasattr(block, "ls1") and not hasattr(block, "ls2"), name
        assert block.norm3.normalized_shape == (jumbo_dim,), (name, block.norm3)
        assert block.J == J, (name, block.J)

    print(
        f"\n=== 5. Forward (B, {int(config['in_chans'])}, {img_size}, {img_size}) "
        "-> (B, num_classes) ==="
    )
    images = torch.randn(
        batch_size, int(config["in_chans"]), img_size, img_size, device=model_device
    )
    logits = model(images)
    features = model.forward_features(images)
    print(
        f"  features={tuple(features.shape)} | logits={tuple(logits.shape)} "
        f"{logits.dtype} | rango=[{logits.min():.4f}, {logits.max():.4f}]"
    )
    assert tuple(features.shape) == (batch_size, J + num_patches, embed_dim), (
        features.shape
    )
    assert tuple(logits.shape) == (batch_size, num_classes), logits.shape
    assert logits.dtype == torch.float32, logits.dtype
    assert torch.isfinite(logits).all(), "logits con NaN/inf"

    if check_backward:
        print("\n=== 6. Diferenciabilidad ===")
        model.zero_grad(set_to_none=True)
        logits.sum().backward()
        without_grad = [name for name, p in model.named_parameters() if p.grad is None]
        non_finite = [
            name
            for name, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        grad_norm = torch.sqrt(
            sum(
                (p.grad.detach() ** 2).sum()
                for p in model.parameters()
                if p.grad is not None
            )
        )
        print(f"  parámetros sin gradiente={without_grad} | con NaN/inf={non_finite}")
        print(f"  norma global del gradiente={float(grad_norm):.6f}")
        assert not without_grad, f"Parámetros sin gradiente: {without_grad}"
        assert not non_finite, f"Gradientes con NaN/inf: {non_finite}"
        assert float(grad_norm) > 0.0, grad_norm
        model.zero_grad(set_to_none=True)

    if check_attn:
        print("\n=== 7. Ruta XAI: get_attn ===")
        with torch.no_grad():
            attn = model.get_attn(images)
        print(
            f"  mapa de atención={tuple(attn.shape)} | "
            f"media={float(attn.mean()):.6f} | "
            f"suma por parche~{float(attn.sum(-1).mean()):.4f}"
        )
        assert tuple(attn.shape) == (batch_size,) + tuple(model.grid_size), attn.shape
        assert torch.isfinite(attn).all(), "mapa de atención con NaN/inf"

    print("\nTodos los chequeos de la Fase 2 pasaron correctamente.")
    return model


def run_timm_smoke_test(
    arch: str = "vit_tiny",
    num_classes: int = NUM_CLASSES,
    batch_size: int = 2,
    seed: int = 0,
    check_backward: bool = True,
    pretrained: bool = False,
    device: Optional[DeviceLike] = None,
) -> nn.Module:
    """Valida un backbone timm (Fase 9) con la API estructural de Jumbo.

    Comprueba:

    1. :func:`build_model` construye el :class:`TimmViTWrapper` con cabeza
       ``embed_dim -> num_classes``.
    2. ``forward`` de ``(B, 3, 224, 224)`` devuelve *logits* ``(B, num_classes)``.
    3. ``forward_features`` devuelve ``(B, 1 + n_parches, embed_dim)`` con
       ``n_parches == grid_size[0] * grid_size[1]`` y ``J == 1``.
    4. ``no_weight_decay()`` contiene nombres presentes en ``named_parameters()``
       (lo que necesita :func:`src.trainer.build_optimizer`).
    5. El grafo es diferenciable y ningún gradiente es ``NaN``/``inf``.

    Parameters
    ----------
    arch:
        Alias del backbone (``"vit_tiny"``, ``"vit_small"``, ``"vit_base"``).
    num_classes:
        Clases de salida (``2``: ``af``/``cc``).
    batch_size:
        Tamaño del lote sintético.
    seed:
        Semilla de la entrada aleatoria.
    check_backward:
        Si se ejecuta ``logits.sum().backward()`` y se revisan los gradientes.
    pretrained:
        Si se cargan los pesos ImageNet-1k (puede requerir red la primera vez).
    device:
        Dispositivo destino (``None`` = CPU).

    Returns
    -------
    torch.nn.Module
        El modelo construido (para inspección en el *notebook* o la consola).
    """
    torch.manual_seed(seed)
    target = torch.device(device) if device is not None else torch.device("cpu")

    print(f"\n=== 1. Construcción ({arch}) ===")
    model = build_model(
        arch, num_classes=num_classes, pretrained=pretrained, device=target
    )
    assert isinstance(model, TimmViTWrapper), type(model)
    print(f"  {model}")
    print(f"  {_parameter_report(model)}")

    print("\n=== 2. forward -> logits ===")
    inputs = torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=target)
    logits = model(inputs)
    print(f"  logits={tuple(logits.shape)} {logits.dtype}")
    assert logits.shape == (batch_size, num_classes), logits.shape

    print("\n=== 3. forward_features y metadatos ===")
    tokens = model.forward_features(inputs)
    n_patches = int(model.grid_size[0] * model.grid_size[1])
    print(
        f"  J={model.J} | embed_dim={model.embed_dim} | grid_size={model.grid_size} "
        f"| n_parches={n_patches}"
    )
    print(f"  features={tuple(tokens.shape)}")
    assert model.J == 1, model.J
    assert tokens.shape == (batch_size, 1 + n_patches, model.embed_dim), tokens.shape
    assert model.num_patches == n_patches, (model.num_patches, n_patches)
    assert model.model.head.out_features == num_classes, model.model.head.out_features

    print("\n=== 4. no_weight_decay ===")
    named = dict(model.named_parameters())
    no_decay = sorted(model.no_weight_decay())
    print(f"  sin decay: {no_decay}")
    for name in no_decay:
        assert name in named, f"{name} no está en named_parameters()"
    assert "model.pos_embed" in no_decay, no_decay

    if check_backward:
        print("\n=== 5. Gradientes ===")
        logits.sum().backward()
        grads = [
            param.grad
            for param in model.parameters()
            if param.requires_grad and param.grad is not None
        ]
        assert grads, "ningún parámetro recibió gradiente"
        for grad in grads:
            assert torch.isfinite(grad).all(), "gradiente no finito"
        print(f"  OK: {len(grads)} tensores con gradiente finito")

    print("\nTodos los chequeos del backbone timm (Fase 9) pasaron correctamente.")
    return model


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Punto de entrada del smoke-test: ``python -m src.models``."""
    parser = argparse.ArgumentParser(
        description=(
            "Smoke-test de modelos: arquitectura Jumbo (Fase 2) o backbones "
            "timm con la API unificada (Fase 9)."
        )
    )
    parser.add_argument(
        "--arch",
        default="jumbo",
        choices=list(VALID_ARCHS),
        help=(
            "Modelo a validar: 'jumbo' (ViT con Jumbo Tokens) o un backbone de "
            "timm ('vit_tiny', 'vit_small', 'vit_base')."
        ),
    )
    parser.add_argument(
        "--size",
        default="base",
        choices=sorted(JUMBO_CONFIGS),
        help="Tamaño Jumbo (sólo con --arch jumbo).",
    )
    parser.add_argument("--num-classes", type=int, default=NUM_CLASSES)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo destino (por defecto CPU; p. ej. 'cuda' o 'cpu').",
    )
    parser.add_argument(
        "--pretrained",
        default=None,
        help=(
            "Sólo --arch jumbo: checkpoint (.pth) opcional para probar la carga "
            "sin la cabeza."
        ),
    )
    parser.add_argument(
        "--timm-pretrained",
        action="store_true",
        help=(
            "Sólo backbones timm: carga los pesos ImageNet-1k del Hub (puede "
            "requerir red la primera vez)."
        ),
    )
    parser.add_argument(
        "--no-backward", action="store_true", help="Omite el chequeo de gradientes."
    )
    parser.add_argument(
        "--no-attn",
        action="store_true",
        help="Omite el chequeo de get_attn (sólo --arch jumbo).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    if args.arch == "jumbo":
        run_smoke_test(
            size=args.size,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            seed=args.seed,
            check_backward=not args.no_backward,
            check_attn=not args.no_attn,
            pretrained_path=args.pretrained,
            device=args.device,
        )
    else:
        if args.pretrained is not None:
            parser.error("--pretrained (.pth) sólo aplica a --arch jumbo.")
        run_timm_smoke_test(
            arch=args.arch,
            num_classes=args.num_classes,
            batch_size=args.batch_size,
            seed=args.seed,
            check_backward=not args.no_backward,
            pretrained=args.timm_pretrained,
            device=args.device,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
