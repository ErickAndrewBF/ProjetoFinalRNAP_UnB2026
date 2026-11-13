"""Red comparadora CrossViT (``S``) para pares de imágenes (Fase 3).

Este módulo implementa lo descrito en ``cline_docs/plan_fase3.md``: la red
comparadora ``S`` del esquema PCNN, que recibe un par de imágenes
``(x1, x2)`` de ``224 x 224`` y decide si pertenecen a la **misma** especie
(``af`` o ``cc``) o a **especies distintas**.

Idea central (CrossViT)
-----------------------
1. Un backbone :class:`src.models.Jumbo` (**compartido**, siamés) extrae los
   tokens de cada imagen: ``(B, J + 196, embed_dim)`` con ``J = 3`` tokens
   jumbo y ``196`` parches de ``16 x 16``.
2. Los tokens se separan en *tokens-resumen* (los ``J`` jumbo) y *parches*.
3. Una o varias rondas de :class:`CrossAttentionBlock` hacen que los tokens
   resumen de una imagen atiendan a los **parches de la otra** (y viceversa),
   sin atención parche-contra-parche de forma cuadrática completa, igual que
   ``CrossTransformer`` de ``cross_vit.py``.
4. Una cabeza MLP sobre ``cat([v1, v2])`` de tamaño ``2 * J * embed_dim``
   devuelve 2 logits ``[same, different]``; la afinidad es
   ``softmax(logits)[:, 0]`` (probabilidad de "misma clase"), en ``[0, 1]``.

Adaptaciones respecto a la referencia
------------------------------------
* ``Attention`` de ``cross_vit.py`` se convierte en :class:`CrossAttention`
  mono-dimensión (``to_q`` sobre la *query*, ``to_kv`` sobre el *context*),
  sin ``ProjectInOut`` porque aquí ambas ramas comparten ``embed_dim``.
* ``CrossTransformer`` se generaliza en :class:`CrossAttentionBlock`: en lugar
  de un ``[CLS]`` único se transforman los ``J`` tokens jumbo, y la
  bidireccionalidad se resuelve con una :class:`CrossAttention` por sentido.
* ``CrossViT(...)`` inspira la cabeza de 2 clases; el ``sep_token`` del
  original se omite (plan, sección 1).
* El backbone es el extractor **congelado** de la Fase 2 (patrón PCNN: el
  clasificador ``C`` no se toca, ``S`` es el módulo entrenable).

Uso
---
::

    import torch
    from src.comparator import build_comparator

    comparator = build_comparator()                # Jumbo base congelado
    x1 = torch.randn(2, 3, 224, 224)
    x2 = torch.randn(2, 3, 224, 224)

    logits = comparator(x1, x2)                    # (2, 2) = [same, diff]
    affinity = comparator.affinity(x1, x2)         # (2,) en [0, 1]

    logits, attn_maps = comparator(x1, x2, return_attn=True)

Smoke-test de validación (sección 7 de ``plan_fase3.md``)::

    env/bin/python -m src.comparator --size base
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from einops import rearrange

from .dataset import IMAGENET_MEAN, IMAGENET_STD, IMAGE_SIZE
from .models import JUMBO_CONFIGS, Jumbo, build_model, get_jumbo_config, VALID_ARCHS

# --------------------------------------------------------------------------- #
# 1. Constantes
# --------------------------------------------------------------------------- #
#: Salidas de la cabeza comparadora: 0 = ``same``, 1 = ``different``.
NUM_DECISIONS: int = 2

#: Nombres de las decisiones en el orden de los logits/softmax.
PAIR_CLASSES: Tuple[str, str] = ("same", "different")

#: Índice de la decisión "misma clase" (usado por ``CrossViTComparator.affinity``).
SAME_INDEX: int = 0

#: Rondas de atención cruzada por defecto (plan, sección 3.3).
DEFAULT_CROSS_ATTN_DEPTH: int = 2

#: Cabezas y dimensión por cabeza de la cross-attention (plan, sección 5:
#: ``heads=8``, ``dim_head=64`` -> ``inner = 512``).
DEFAULT_CROSS_ATTN_HEADS: int = 8
DEFAULT_CROSS_ATTN_DIM_HEAD: int = 64

#: Dimensión oculta de la cabeza de decisión (plan, sección 3.3).
DEFAULT_HEAD_HIDDEN: int = 1024

#: Dropout de la cabeza de decisión (es grande: 4608 -> 1024).
DEFAULT_HEAD_DROPOUT: float = 0.1

LOGGER = logging.getLogger(__name__)

#: Tipos auxiliares legibles en las firmas.
DeviceLike = Union[str, torch.device]


# --------------------------------------------------------------------------- #
# 2. Cross-attention (adaptación mono-dimensión de Attention de cross_vit.py)
# --------------------------------------------------------------------------- #
class CrossAttention(nn.Module):
    """Atención multi-cabeza de una rama (*query*) sobre otra (*context*).

    Reproduce la ``Attention`` de ``cross_vit.py`` sin ``ProjectInOut``: la
    query viene de una imagen y las claves/valores de la otra, ambas con la
    misma dimensión ``dim``.

    Parameters
    ----------
    dim:
        Dimensión de los tokens de entrada y de salida (``embed_dim``).
    num_heads:
        Número de cabezas de atención.
    dim_head:
        Dimensión por cabeza; ``inner = num_heads * dim_head``.
    dropout:
        Dropout aplicado a las probabilidades de atención.
    kv_include_self:
        Si es ``True`` (por defecto), la *query* se concatena al *context*
        antes de proyectar ``k``/``v``, de modo que cada token puede mirarse a
        sí mismo (fiel a ``CrossTransformer``).
    bias:
        Si ``to_q``/``to_kv`` llevan sesgo (``False`` en la referencia);
        ``to_out`` siempre lo lleva.

    Attributes
    ----------
    inner_dim : int
        ``num_heads * dim_head`` (``512`` con los valores por defecto).
    scale : float
        ``dim_head ** -0.5``, el factor ``1 / sqrt(d_k)``.

    Notes
    -----
    ``x`` ``(B, N, dim)`` y ``context`` ``(B, M, dim)`` producen
    ``out`` ``(B, N, dim)``; con ``kv_include_self=True`` las claves/valores
    tienen ``M + N`` tokens. El mapa de atención es
    ``(B, num_heads, N, N + M)`` y suma ``1`` en la última dimensión.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = DEFAULT_CROSS_ATTN_HEADS,
        dim_head: int = DEFAULT_CROSS_ATTN_DIM_HEAD,
        dropout: float = 0.0,
        kv_include_self: bool = True,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim debe ser positivo, se recibió {dim!r}.")
        if num_heads <= 0:
            raise ValueError(f"num_heads debe ser positivo, se recibió {num_heads!r}.")
        if dim_head <= 0:
            raise ValueError(f"dim_head debe ser positivo, se recibió {dim_head!r}.")

        inner_dim = int(dim_head) * int(num_heads)
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.dim_head = int(dim_head)
        self.inner_dim = inner_dim
        self.scale = float(dim_head) ** -0.5
        self.kv_include_self = bool(kv_include_self)

        self.to_q = nn.Linear(dim, inner_dim, bias=bias)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=bias)
        self.to_out = nn.Linear(inner_dim, dim)
        self.attend = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        kv_include_self: Optional[bool] = None,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Atiende ``x`` (query) sobre ``context`` (claves/valores).

        Parameters
        ----------
        x:
            Tokens *query* ``(B, N, dim)`` (aquí los ``J`` tokens jumbo).
        context:
            Tokens de contexto ``(B, M, dim)`` (aquí los parches de la otra
            imagen).
        kv_include_self:
            Sobrescribe ``self.kv_include_self`` en esta llamada
            (``None`` = usar el valor del módulo).
        return_attn:
            Si es ``True`` devuelve también el mapa de atención.

        Returns
        -------
        torch.Tensor or tuple
            ``out`` ``(B, N, dim)`` o ``(out, attn)`` con ``attn`` de forma
            ``(B, num_heads, N, N + M)`` (``(B, num_heads, N, M)`` si
            ``kv_include_self=False``).
        """
        include_self = (
            self.kv_include_self if kv_include_self is None else kv_include_self
        )
        if x.dim() != 3 or context.dim() != 3:
            raise ValueError(
                "x y context deben ser (B, N, dim); se recibió "
                f"{tuple(x.shape)} y {tuple(context.shape)}."
            )
        if include_self:
            context = torch.cat((x, context), dim=1)

        q = self.to_q(x)
        k, v = self.to_kv(context).chunk(2, dim=-1)

        q = rearrange(q, "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(k, "b m (h d) -> b h m d", h=self.num_heads)
        v = rearrange(v, "b m (h d) -> b h m d", h=self.num_heads)

        attn = self.attend(
            torch.einsum("b h n d, b h m d -> b h n m", q, k) * self.scale
        )
        out = torch.einsum("b h n m, b h m d -> b h n d", self.dropout(attn), v)
        out = self.to_out(rearrange(out, "b h n d -> b n (h d)"))

        if return_attn:
            # El mapa devuelto es el pre-dropout (interpretable); el dropout
            # sólo afecta al camino hacia ``out``.
            return out, attn
        return out

    def extra_repr(self) -> str:
        return (
            f"dim={self.dim}, num_heads={self.num_heads}, "
            f"dim_head={self.dim_head}, inner_dim={self.inner_dim}, "
            f"kv_include_self={self.kv_include_self}"
        )


# --------------------------------------------------------------------------- #
# 3. Bloque de atención cruzada bidireccional (plan, sección 3.2)
# --------------------------------------------------------------------------- #
class PreNorm(nn.Module):
    """``LayerNorm`` previa a ``fn`` (pre-normalización de ``cross_vit.py``).

    Aplica ``fn(norm(x), context, **kwargs)``; se usa para estabilizar cada
    ronda de atención cruzada sin alterar los tokens originales (el residual
    se suma fuera del bloque).
    """

    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fn = fn

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        return self.fn(self.norm(x), context, return_attn=return_attn)

    def extra_repr(self) -> str:
        return f"norm={self.norm.normalized_shape}, fn={self.fn.__class__.__name__}"


class CrossAttentionBlock(nn.Module):
    """Una ronda **bidireccional** de atención cruzada (plan, sección 3.2).

    Generaliza el ``CrossTransformer`` de ``cross_vit.py`` a ``J``
    tokens-resumen por imagen:

    * ``cls1' = cls1 + CrossAttention(cls1, patches2)``: la imagen 1 atiende a
      los parches de la 2;
    * ``cls2' = cls2 + CrossAttention(cls2, patches1)``: la imagen 2 atiende a
      los parches de la 1.

    Sólo se transforman los tokens resumen; los parches quedan intactos y
    actúan como memoria de la otra imagen.

    Parameters
    ----------
    dim:
        Dimensión de los tokens (``embed_dim``).
    num_heads, dim_head, dropout:
        Se pasan a cada :class:`CrossAttention`.
    kv_include_self:
        Si ``True``, cada token resumen se incluye en sus claves/valores.
    pre_norm:
        Si ``True`` (por defecto) cada atención va dentro de un
        :class:`PreNorm`, fiel a ``cross_vit.py``.

    Attributes
    ----------
    attn_1_2 : torch.nn.Module
        Atención de la imagen 1 sobre los parches de la 2.
    attn_2_1 : torch.nn.Module
        Atención de la imagen 2 sobre los parches de la 1.

    Notes
    -----
    Cada sentido tiene su propia :class:`CrossAttention` (no se comparten
    pesos entre ``1 -> 2`` y ``2 -> 1``), igual que el ``CrossTransformer``
    original, que dedica un módulo de atención por rama.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = DEFAULT_CROSS_ATTN_HEADS,
        dim_head: int = DEFAULT_CROSS_ATTN_DIM_HEAD,
        dropout: float = 0.0,
        kv_include_self: bool = True,
        pre_norm: bool = True,
    ) -> None:
        super().__init__()
        self.pre_norm = bool(pre_norm)

        attn_1_2 = CrossAttention(
            dim,
            num_heads=num_heads,
            dim_head=dim_head,
            dropout=dropout,
            kv_include_self=kv_include_self,
        )
        attn_2_1 = CrossAttention(
            dim,
            num_heads=num_heads,
            dim_head=dim_head,
            dropout=dropout,
            kv_include_self=kv_include_self,
        )
        self.attn_1_2 = PreNorm(dim, attn_1_2) if self.pre_norm else attn_1_2
        self.attn_2_1 = PreNorm(dim, attn_2_1) if self.pre_norm else attn_2_1

    def forward(
        self,
        cls1: torch.Tensor,
        patches1: torch.Tensor,
        cls2: torch.Tensor,
        patches2: torch.Tensor,
        return_attn: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Aplica la ronda cruzada a los tokens resumen de ambas imágenes.

        Parameters
        ----------
        cls1, cls2:
            Tokens resumen ``(B, J, dim)`` de cada imagen.
        patches1, patches2:
            Tokens de parche ``(B, num_patches, dim)`` de cada imagen.
        return_attn:
            Si es ``True`` devuelve también los dos mapas de atención.

        Returns
        -------
        tuple
            ``(cls1', cls2', attn_1_to_2, attn_2_to_1)``; los mapas son
            ``None`` cuando ``return_attn=False``.
        """
        if return_attn:
            out_1_2, attn_1_2 = self.attn_1_2(cls1, patches2, return_attn=True)
            out_2_1, attn_2_1 = self.attn_2_1(cls2, patches1, return_attn=True)
        else:
            out_1_2 = self.attn_1_2(cls1, patches2)
            out_2_1 = self.attn_2_1(cls2, patches1)
            attn_1_2 = None
            attn_2_1 = None

        return cls1 + out_1_2, cls2 + out_2_1, attn_1_2, attn_2_1


# --------------------------------------------------------------------------- #
# 4. Comparador CrossViT (clase principal, plan sección 3.3)
# --------------------------------------------------------------------------- #
class CrossViTComparator(nn.Module):
    """Red comparadora ``S``: ¿dos imágenes son de la misma especie?

    Recibe un par ``(x1, x2)`` de imágenes ``(B, 3, 224, 224)``, extrae los
    tokens de cada una con un backbone :class:`src.models.Jumbo`
    **compartido** (siamés) y aplica ``cross_attn_depth`` rondas de
    :class:`CrossAttentionBlock` entre los tokens resumen de una imagen y los
    parches de la otra. La cabeza final devuelve 2 logits
    ``[same, different]``.

    Parameters
    ----------
    size:
        Tamaño de :data:`src.models.JUMBO_CONFIGS` usado para el backbone
        (``"base"`` por defecto: ``embed_dim=768``, ``J=3``, ``196`` parches).
    hidden:
        Neuronas ocultas de la cabeza de decisión (``1024``).
    cross_attn_depth:
        Número de rondas de atención cruzada (``2``).
    cross_attn_heads, cross_attn_dim_head:
        Cabezas y dimensión por cabeza de la cross-attention (``8`` y ``64``
        -> ``inner = 512``), independientes de las del backbone.
    dropout:
        Dropout de las probabilidades de atención cruzada.
    head_dropout:
        Dropout de la cabeza de decisión.
    kv_include_self:
        Si ``True``, los tokens resumen se incluyen en sus claves/valores.
    pre_norm:
        Si ``True``, ``LayerNorm`` previa en cada atención (``cross_vit.py``).
    freeze_backbone:
        Si ``True`` (por defecto) el backbone queda congelado
        (``requires_grad=False``) y sólo se entrenan cross-attention + cabeza,
        fiel al patrón PCNN (``C`` intacto, ``S`` entrenable).
    pretrained_path:
        Checkpoint opcional del backbone (Fase 2); la cabeza del clasificador
        se descarta (:func:`src.models.load_pretrained_weights`).
    device:
        Dispositivo destino del comparador completo; ``None`` deja todo en CPU.
    **backbone_overrides:
        Sobrescrituras de la configuración del backbone (p. ej.
        ``drop_path_rate=0.0``). No se admite ``num_classes``: la cabeza del
        backbone es irrelevante porque sólo se usa ``forward_features``.

    Attributes
    ----------
    backbone : Jumbo
        Extractor compartido de la Fase 2 (una sola instancia).
    cross_attn : torch.nn.ModuleList
        ``cross_attn_depth`` bloques :class:`CrossAttentionBlock`.
    head : torch.nn.Sequential
        ``LayerNorm(2*J*embed_dim) -> Linear(-> hidden) -> GELU -> Dropout ->
        Linear(-> 2)``.
    embed_dim, J, jumbo_dim, num_patches, feature_dim : int
        Metadatos derivados del backbone; ``feature_dim = 2 * J * embed_dim``
        (``4608`` en ``base``).
    num_classes : int
        Salidas de la cabeza (``2``: ``same``/``different``).

    Raises
    ------
    ValueError
        Si ``size`` es desconocido, si ``hidden``/``cross_attn_depth`` no son
        positivos o si ``backbone_overrides`` contiene claves inválidas.

    Examples
    --------
    >>> import torch
    >>> comparator = CrossViTComparator(cross_attn_depth=1, hidden=64).eval()
    >>> logits = comparator(torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224))
    >>> logits.shape
    torch.Size([1, 2])
    """


    def __init__(
        self,
        arch: str = "jumbo",
        size: str = "base",
        hidden: int = DEFAULT_HEAD_HIDDEN,
        cross_attn_depth: int = DEFAULT_CROSS_ATTN_DEPTH,
        cross_attn_heads: int = DEFAULT_CROSS_ATTN_HEADS,
        cross_attn_dim_head: int = DEFAULT_CROSS_ATTN_DIM_HEAD,
        dropout: float = 0.0,
        head_dropout: float = DEFAULT_HEAD_DROPOUT,
        kv_include_self: bool = True,
        pre_norm: bool = True,
        freeze_backbone: bool = True,
        pretrained_path: Optional[Union[str, Path]] = None,
        device: Optional[DeviceLike] = None,
        **backbone_overrides: Any,
    ) -> None:
        super().__init__()
        self.arch = str(arch).strip().lower()

        if hidden <= 0:
            raise ValueError(f"hidden debe ser positivo, se recibió {hidden!r}.")
        if cross_attn_depth <= 0:
            raise ValueError(f"cross_attn_depth debe ser >= 1, se recibió {cross_attn_depth!r}.")
        if "num_classes" in backbone_overrides:
            raise ValueError("num_classes no se puede sobrescribir.")

        if self.arch == "jumbo":
            config = get_jumbo_config(size, num_classes=NUM_DECISIONS)
            unknown = sorted(set(backbone_overrides) - set(config))
            if unknown:
                raise ValueError(f"Overrides desconocidos para {size!r}: {unknown}")
        elif backbone_overrides:
            raise ValueError("Backbones timm no aceptan sobrescrituras de configuración.")

        self.size = size
        self.hidden = int(hidden)
        self.cross_attn_depth = int(cross_attn_depth)
        self.cross_attn_heads = int(cross_attn_heads)
        self.cross_attn_dim_head = int(cross_attn_dim_head)
        self.dropout = float(dropout)
        self.head_dropout = float(head_dropout)
        self.num_classes = NUM_DECISIONS

        # Backbone dinámico: Jumbo o TimmViTWrapper
        self.backbone = build_model(
            arch=self.arch,
            size=size,
            num_classes=NUM_DECISIONS,
            pretrained=False,
            pretrained_path=pretrained_path if self.arch == "jumbo" else None,
            device=None,
            **backbone_overrides
        )

        self.embed_dim = int(self.backbone.embed_dim)
        self.J = int(self.backbone.J)
        self.jumbo_dim = self.J * self.embed_dim
        self.num_patches = int(self.backbone.grid_size[0] * self.backbone.grid_size[1])
        self.feature_dim = 2 * self.jumbo_dim

        self.cross_attn = nn.ModuleList([
            CrossAttentionBlock(
                self.embed_dim, num_heads=self.cross_attn_heads,
                dim_head=self.cross_attn_dim_head, dropout=self.dropout,
                kv_include_self=kv_include_self, pre_norm=pre_norm,
            ) for _ in range(self.cross_attn_depth)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(self.hidden, NUM_DECISIONS),
        )

        self.freeze_backbone = bool(freeze_backbone)
        if self.freeze_backbone:
            self.freeze()
        if device is not None:
            self.to(device)

        LOGGER.info(
            "CrossViTComparator construido: size=%s | embed_dim=%d | J=%d | "
            "num_patches=%d | feature_dim=%d | depth=%d | backbone_congelado=%s",
            size,
            self.embed_dim,
            self.J,
            self.num_patches,
            self.feature_dim,
            self.cross_attn_depth,
            self.freeze_backbone,
        )

    # ----------------------------------------------------------------- #
    # Congelamiento / inspección
    # ----------------------------------------------------------------- #
    @property
    def out_features(self) -> int:
        """Número de logits de la cabeza (``2``: ``same``/``different``)."""
        return int(self.head[-1].out_features)

    def freeze(self) -> "CrossViTComparator":
        """Congela el backbone (``requires_grad=False``) y lo marca como tal.

        Deja entrenables únicamente :attr:`cross_attn` y :attr:`head`, igual
        que el PCNN de referencia, donde el extractor ``C`` no se reentrena.

        Returns
        -------
        CrossViTComparator
            El propio módulo, para poder encadenar llamadas.
        """
        for param in self.backbone.parameters():
            param.requires_grad_(False)
        self.freeze_backbone = True
        return self

    def unfreeze(self) -> "CrossViTComparator":
        """Vuelve a hacer entrenables los parámetros del backbone.

        Returns
        -------
        CrossViTComparator
            El propio módulo, para poder encadenar llamadas.
        """
        for param in self.backbone.parameters():
            param.requires_grad_(True)
        self.freeze_backbone = False
        return self

    def backbone_parameters(self) -> List[nn.Parameter]:
        """Parámetros del extractor compartido (``self.backbone``)."""
        return [param for param in self.backbone.parameters()]

    def trainable_parameters(self) -> List[nn.Parameter]:
        """Parámetros con ``requires_grad=True`` (cross-attention + cabeza)."""
        return [param for param in self.parameters() if param.requires_grad]

    def extra_repr(self) -> str:
        return (
            f"size={self.size}, embed_dim={self.embed_dim}, J={self.J}, "
            f"num_patches={self.num_patches}, feature_dim={self.feature_dim}, "
            f"depth={self.cross_attn_depth}, hidden={self.hidden}, "
            f"freeze_backbone={self.freeze_backbone}"
        )

    # ----------------------------------------------------------------- #
    # Utilidades de tokens
    # ----------------------------------------------------------------- #
    def _split_tokens(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Separa los ``J`` tokens resumen de los parches (plan, sección 3.3).

        Parameters
        ----------
        z:
            Salida de ``backbone.forward_features`` ``(B, J + num_patches,
            embed_dim)``.

        Returns
        -------
        tuple of torch.Tensor
            ``(cls, patches)`` con formas ``(B, J, embed_dim)`` y
            ``(B, num_patches, embed_dim)``.

        Raises
        ------
        ValueError
            Si ``z`` no es ``(B, J + num_patches, embed_dim)``.
        """
        expected = self.J + self.num_patches
        if z.dim() != 3 or z.size(1) != expected or z.size(-1) != self.embed_dim:
            raise ValueError(
                "z debe ser (B, "
                f"{expected}, {self.embed_dim}); se recibió {tuple(z.shape)}."
            )
        return z[:, : self.J], z[:, self.J :]

    # ----------------------------------------------------------------- #
    # Pase forward (plan, sección 4)
    # ----------------------------------------------------------------- #
    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        return_attn: bool = False,
    ) -> Union[
        torch.Tensor, Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]
    ]:
        """Logits ``[same, different]`` para el par ``(x1, x2)``.

        Flujo (plan, sección 4)::

            z1 = backbone.forward_features(x1)   # (B, J + 196, embed_dim)
            z2 = backbone.forward_features(x2)   # (B, J + 196, embed_dim)
            cls1, patches1 = z1[:, :J], z1[:, J:]
            cls2, patches2 = z2[:, :J], z2[:, J:]
            for block in self.cross_attn:        # depth rondas
                cls1, cls2, a12, a21 = block(cls1, patches1, cls2, patches2)
            v1, v2 = cls1.flatten(1), cls2.flatten(1)
            logits = head(cat([v1, v2], dim=1))  # (B, 2)

        Parameters
        ----------
        x1, x2:
            Lotes de imágenes ``(B, 3, 224, 224)`` (mismo tamaño de lote).
        return_attn:
            Si es ``True`` devuelve también los mapas de atención de cada
            ronda, en el formato ``[(attn_1_to_2, attn_2_to_1), ...]``.

        Returns
        -------
        torch.Tensor or tuple
            ``logits`` ``(B, 2)``, o ``(logits, attn_maps)`` cuando
            ``return_attn=True``. Cada mapa tiene forma
            ``(B, cross_attn_heads, J, J + num_patches)``.

        Notes
        -----
        La cabeza concatena ``[v1, v2]`` en orden fijo, por lo que el par no
        es exactamente simétrico: el entrenamiento podrá usar ``(x2, x1)``
        como aumento de pares (plan, sección 4).
        """
        z1 = self.backbone.forward_features(x1)
        z2 = self.backbone.forward_features(x2)

        cls1, patches1 = self._split_tokens(z1)
        cls2, patches2 = self._split_tokens(z2)

        attn_maps: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block in self.cross_attn:
            cls1, cls2, attn_1_2, attn_2_1 = block(
                cls1, patches1, cls2, patches2, return_attn=return_attn
            )
            if return_attn:
                attn_maps.append((attn_1_2, attn_2_1))

        v1 = rearrange(cls1, "b l d -> b (l d)")  # (B, J * embed_dim)
        v2 = rearrange(cls2, "b l d -> b (l d)")  # (B, J * embed_dim)

        logits = self.head(torch.cat([v1, v2], dim=-1))  # (B, 2)

        if return_attn:
            return logits, attn_maps
        return logits

    def affinity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Probabilidad de **misma clase** para el par ``(x1, x2)``.

        ``affinity = softmax(logits, dim=1)[:, 0]`` (plan, secciones 3.3 y 4),
        un valor en ``[0, 1]`` interpretable como puntuación de similitud.

        Parameters
        ----------
        x1, x2:
            Lotes de imágenes ``(B, 3, 224, 224)``.

        Returns
        -------
        torch.Tensor
            ``(B,)`` con ``P(same)``; diferenciable respecto a la cabeza y a
            la cross-attention (el backbone congelado no recibe gradientes).
        """
        logits = self(x1, x2)
        return torch.softmax(logits, dim=-1)[:, SAME_INDEX]


# --------------------------------------------------------------------------- #
# 5. Factoría (plan, sección 6)
# --------------------------------------------------------------------------- #
def build_comparator(
    arch: str = "jumbo",
    size: str = "base",
    hidden: int = DEFAULT_HEAD_HIDDEN,
    cross_attn_depth: int = DEFAULT_CROSS_ATTN_DEPTH,
    cross_attn_heads: int = DEFAULT_CROSS_ATTN_HEADS,
    cross_attn_dim_head: int = DEFAULT_CROSS_ATTN_DIM_HEAD,
    dropout: float = 0.0,
    head_dropout: float = DEFAULT_HEAD_DROPOUT,
    freeze_backbone: bool = True,
    pretrained_path: Optional[Union[str, Path]] = None,
    device: Optional[DeviceLike] = None,
    **backbone_overrides: Any,
) -> CrossViTComparator:
    """Factoría de :class:`CrossViTComparator` (red comparadora ``S``).

    Construye el backbone con :func:`src.models.build_jumbo`, lo congela si
    ``freeze_backbone=True`` y añade la cross-attention y la cabeza binaria.

    Parameters
    ----------
    size:
        Tamaño Jumbo del backbone (``"base"`` por defecto).
    hidden:
        Neuronas ocultas de la cabeza de decisión (``1024``).
    cross_attn_depth:
        Rondas de atención cruzada (``2``).
    cross_attn_heads, cross_attn_dim_head:
        Cabezas y dimensión por cabeza de la cross-attention (``8``/``64``).
    dropout:
        Dropout de las probabilidades de atención cruzada.
    head_dropout:
        Dropout de la cabeza de decisión.
    freeze_backbone:
        Congela el backbone (patrón PCNN: sólo se entrena ``S``).
    pretrained_path:
        Checkpoint opcional del backbone (Fase 2), sin la cabeza original.
    device:
        Dispositivo destino del comparador; ``None`` deja todo en CPU.
    **backbone_overrides:
        Sobrescrituras de la configuración del backbone (``drop_path_rate``,
        ``depth``, etc.). ``num_classes`` no está permitido.

    Returns
    -------
    CrossViTComparator
        Modelo listo para ``forward``:
        ``((B, 3, 224, 224), (B, 3, 224, 224)) -> (B, 2)``.

    Raises
    ------
    ValueError
        Si ``size`` es desconocido o alguna sobrescritura no es válida.

    Examples
    --------
    >>> import torch
    >>> comparator = build_comparator("base", cross_attn_depth=1, hidden=64)
    >>> comparator(torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 224)).shape
    torch.Size([1, 2])
    """
    return CrossViTComparator(
        arch=arch,
        size=size,
        hidden=hidden,
        cross_attn_depth=cross_attn_depth,
        cross_attn_heads=cross_attn_heads,
        cross_attn_dim_head=cross_attn_dim_head,
        dropout=dropout,
        head_dropout=head_dropout,
        freeze_backbone=freeze_backbone,
        pretrained_path=pretrained_path,
        device=device,
        **backbone_overrides,
    )


# --------------------------------------------------------------------------- #
# 6. Smoke-test de validación (plan_fase3.md, sección 7)
# --------------------------------------------------------------------------- #
def _parameter_report(model: nn.Module) -> str:
    """Resumen legible del número de parámetros (total y entrenables)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return f"parámetros={total:,} (entrenables={trainable:,})"


def _random_pair(
    batch_size: int,
    image_size: int = IMAGE_SIZE,
    device: Optional[DeviceLike] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Par de lotes sintéticos ``(x1, x2)`` normalizados como en la Fase 1.

    Se generan píxeles uniformes en ``[0, 1]`` y se normalizan con
    ``IMAGENET_MEAN``/``IMAGENET_STD`` de :mod:`src.dataset`, de modo que el
    smoke-test use la misma escala que los datos reales.
    """
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    shape = (int(batch_size), 3, int(image_size), int(image_size))
    x1 = (torch.rand(shape, device=device) - mean) / std
    x2 = (torch.rand(shape, device=device) - mean) / std
    return x1, x2
