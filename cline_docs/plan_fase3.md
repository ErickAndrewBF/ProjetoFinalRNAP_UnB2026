Plan Fase 3 — src/comparator.py (CrossViTComparator) 0. Objetivo
Crear src/comparator.py con la red comparadora S (CrossViTComparator), basada en el diseño CrossViT del paper PCNN. La red recibe un par de imágenes (x1, x2) de 224×224, extrae tokens de parche reutilizando la estructura de extracción de características del Jumbo base (Fase 2), aplica atención cruzada (cross-attention) entre los parches de ambas imágenes y devuelve logits binarios [misma clase | diferente clase] junto con una puntuación de afinidad en [0,1].

1. Análisis estricto de la referencia (cross_vit.py y transformer.py)
   Componente (cross_vit.py) Rol Qué se reutiliza/adapta
   Attention(dim, heads, dim_head, dropout) Primitiva de cross-attention: to_q sobre la rama query, to_kv sobre el context; con kv_include_self=True añade la query a las claves/valores y devuelve también el mapa de atención Se adapta a CrossAttention (mono-dimensión, sin ProjectInOut)
   CrossTransformer(sm_dim, lg_dim, depth, ...) Separa token [CLS] vs tokens de parche; el CLS de la rama A atiende a los parches de la rama B (y viceversa). Solo se transforma el CLS; los parches no cambian Inspiración directa de CrossAttentionBlock
   MultiScaleEncoder / Transformer Self-attention por rama antes del cross-attention (opcional) Opcional; el backbone Jumbo ya aplica self-attention
   CrossViT(...) Comparador completo que embebe imágenes crudas con 2 tamaños de parche (12/16) y termina en fc0/fc1/fc2 -> num_classes=2 Referencia de cabecera: logits de 2 clases + sep_token (que aquí se omite)
   transformer.py (Transformer_AdvisingNetwork/ViT_AdvisingNetwork) Patrón real del PCNN: extractor preentrenado (ResNet/ViT) + CrossTransformer + BinaryMLP(2·dim+2, 32) + agg_branch Linear(2,1) Confirma el patrón extractor congelado + cross-attention + cabeza binaria
   Conclusiones clave:

La cross-attention se hace entre el token-resumen de una imagen y los parches de la otra (no parche-contra-parche de forma cuadrática completa), como en CrossTransformer.
La salida es una decisión binaria same/different: 2 logits (CrossViT) o 1 logit escalar (agg_branch). Nosotros tomamos la vía de 2 logits + softmax (fiel a CrossViT), con la afinidad = softmax(logits)[:, 0] ∈ [0,1]. 2. Dependencias internas
Reutilizar de src.models:
build_jumbo(size="base", num_classes=2, pretrained_path=None, device=None, \*\*overrides) como factoría del backbone (solo se usará forward_features).
Jumbo, JUMBO_CONFIGS, get_jumbo_config para leer embed_dim, num_heads, J y derivar num_patches desde backbone.grid_size.
load_pretrained_weights (opcional) para inicializar el backbone con pesos preentrenados.
Reutilizar de src.dataset: IMAGE_SIZE (224), IMAGENET_MEAN/IMAGENET_STD (solo para el smoke-test).
Sin dependencias externas nuevas: torch, torch.nn, torch.nn.functional, einops ya están en requirements.txt. La CrossAttention será un módulo propio (la Attention de src.models es self-attention con un solo qkv; no sirve para cross-attention sin cambios, por lo que se adapta la Attention de cross_vit.py).
Extender src/**init**.py con \_COMPARATOR_API y su entrada en \_LAZY_API (mismo patrón PEP 562 que \_MODEL_API/\_DATASET_API). 3. Arquitectura de la clase CrossViTComparator
Tres módulos:

3.1 CrossAttention(nn.Module) (adaptación de Attention de cross_vit.py, mono-dimensión):

to_q = Linear(dim, inner), to_kv = Linear(dim, 2·inner), to_out = Linear(inner, dim), inner = heads·dim_head.
forward(x, context, kv_include_self=True, return_attn=False):
q = to_q(x), k,v = to_kv(context).chunk(2);
opcional context = cat([x, context], dim=1) para que la query se vea como clave/valor (fiel a CrossTransformer);
softmax attention con escala dim_head\*\*-0.5, proyección to_out, y retorno opcional del mapa de atención.
3.2 CrossAttentionBlock(nn.Module) (1 ronda bidireccional, generalización de CrossTransformer a J tokens-resumen):

Entrada (cls1, patches1, cls2, patches2).
cls1' = cls1 + CrossAttention(cls1, patches2) (la imagen 1 atiende a los parches de la 2).
cls2' = cls2 + CrossAttention(cls2, patches1).
Devuelve (cls1', cls2', attn_1→2, attn_2→1). Pre-normalización con PreNorm opcional (fiel a cross_vit.py).
3.3 CrossViTComparator(nn.Module) (clase principal):

self.backbone: instancia Jumbo (vía build*jumbo). Compartido entre ambas imágenes (Siamese, weight-tied).
self.freeze_backbone (default True): congela el backbone (requires_grad*(False)), dejando entrenables solo cross-attention + cabeza (patrón PCNN: el clasificador C queda intacto; S es el módulo entrenable).
self.cross*attn = nn.ModuleList([CrossAttentionBlock(...) for * in range(cross_attn_depth)]) con cross_attn_depth=2.
self.head = Sequential(LayerNorm(2·J·embed_dim), Linear(2·J·embed_dim → hidden), GELU, Dropout, Linear(hidden → 2)) con hidden configurable (default 1024).
Métodos:
forward(x1, x2, return_attn=False) -> (B, 2) (logits [same, diff]).
affinity(x1, x2) -> (B,) = softmax(logits, dim=1)[:, 0] ∈ [0,1] (P(misma clase)).
\_split_tokens(z) → (cls=z[:, :J], patches=z[:, J:]). 4. Flujo del pase forward con tensores pares (x1, x2)

x1, x2 : (B, 3, 224, 224)

z1 = backbone.forward_features(x1) # (B, J+196, 768)
z2 = backbone.forward_features(x2) # (B, J+196, 768)

cls1, patches1 = z1[:, :J], z1[:, J:] # (B, J, 768), (B, 196, 768)
cls2, patches2 = z2[:, :J], z2[:, J:] # (B, J, 768), (B, 196, 768)

for block in self.cross_attn: # depth=2 rondas
cls1, cls2, a12, a21 = block(cls1, patches1, cls2, patches2)

v1 = cls1.flatten(1) # (B, J\*768) = (B, 2304)
v2 = cls2.flatten(1) # (B, 2304)

logits = self.head(cat([v1, v2], dim=1)) # (B, 2) = [same, diff]
affinity = softmax(logits, dim=1)[:, 0] # (B,) en [0,1]
Nota de simetría: la cross-attention es bidireccional y el backbone es compartido, pero la cabeza concatena [v1, v2] en orden fijo. Para que same/different sea invariante al orden, el entrenamiento (fase posterior) podrá alimentar (x1,x2) y (x2,x1) como aumento de pares (práctica estándar Siamese). No se impone simetría en esta fase.

5. Integración dimensional (224×224 + Jumbo base)
   Paso Forma Comentario
   Entrada (B, 3, 224, 224) IMAGE_SIZE=224, patch_size=16
   backbone.patch_embed (B, 196, 768) grid_size=(14,14), 196 parches

- pos_embed + cat(jumbo_token) (B, 199, 768) J=3 tokens jumbo al frente (posiciones 0..2)
  bloques + norm (forward_features) (B, 199, 768) reutilizado tal cual de Fase 2
  split cls=(B,3,768), patches=(B,196,768) tokens-resumen = jumbo; parches = resto
  Cross-attention query (B,3,768) vs k/v (B,196,768), heads=8, dim_head=64 → inner=512 salida (B,3,768)
  cabeza 2·3·768 = 4608 → hidden=1024 → 2 embed_dim=768, J=3, num_heads=12
  num_patches no se hardcodea: se deriva de backbone.grid_size[0] \* backbone.grid_size[1] (robusto si se cambia img_size/patch_size).

6. Secuencia de implementación (en Act mode)
   Crear src/comparator.py con docstring enlazando a cline_docs/plan_fase3.md.
   Implementar en orden: CrossAttention → CrossAttentionBlock → CrossViTComparator → factoría build_comparator(...).
   Añadir bloque if **name** == "**main**": con smoke-test (misma convención que src/dataset.py y src/models.py).
   Extender src/**init**.py: \_COMPARATOR_API = ("CrossViTComparator", "build_comparator", ...) y su entrada en \_LAZY_API/**all**.
7. Validación (en Act mode)
   build_comparator() → forward(torch.randn(2,3,224,224), torch.randn(2,3,224,224)) da (2, 2); affinity(...) en [0,1].
   Verificar que el backbone es compartido (una sola instancia Jumbo), que freeze_backbone=True deja sus parámetros sin requires_grad, y que head.out_features == 2.
   Verificar formas intermedias (B, 199, 768) → split (3, 196) → cross-attention (B,3,768).
   Verificar finitud, diferenciabilidad (logits.sum().backward()) y forma de los mapas de atención con return_attn=True.
