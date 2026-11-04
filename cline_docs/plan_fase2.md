Plan Fase 2 — src/models.py (Jumbo ViT para clasificación binaria) 0. Objetivo
Crear src/models.py con:

Un Vision Transformer base (embed_dim=768, depth=12, heads=12, patch=16) portado de referencias_codigo/jumbo/models/vision_transformer.py.
La lógica de Jumbo Tokens portada de referencias_codigo/jumbo/models/jumbo.py: se sustituye el token CLS por J tokens "jumbo" y se añade un MLP compartido (uno solo para todos los bloques) que actúa sobre esos tokens.
La capa lineal de clasificación ajustada a 2 clases (af = Anastrepha, cc = Ceratitis).

1. Qué aporta cada archivo de la referencia (análisis estricto)
   Archivo Contenido relevante para Fase 2
   models/vision_transformer.py Attention, LayerScale, Block, VisionTransformer, resample_abs_pos_embed. El ViT clásico usa cls_token + head = Linear(embed_dim, num_classes) y forward_head devuelve head(x[:, 0]).
   models/jumbo.py JumboBlock(Block) (sustituye el MLP de los primeros J tokens por un MLP compartido y deja el MLP normal solo a los patches) y Jumbo(VisionTransformer) (reemplaza cls_token por jumbo_token de forma (1, J, embed_dim) y usa head = Linear(embed_dim + J\*embed_dim, num_classes)).
   configs.py get_config(size) con tamaños pico/nano/tiny/small/base. base: embed_dim=768, depth=12, num_heads=12, J=3, img_size=224.
   eval_i1k.py Muestra el patrón de instanciación y carga de pesos: J = kwargs.pop("J"), Jumbo(device, J, \*\*kwargs), torch.load(..., weights_only=True), model.load_state_dict(weights).
   data_loading.py, visualize_attn.py, measure_speed.py No necesarios para el modelo en sí (solo datos/eval/atención).
   Hallazgos clave del código fuente:

Jumbo.forward_features: patch_embed → +pos_embed → concat(jumbo_token) → blocks(x, self.jumbo_mlp) → norm.
Jumbo.forward_head:
x_jumbo = rearrange(x[:, :J], "b l d -> b (l d)") → (B, J*embed_dim).
x_patches = x[:, J:].mean(dim=1) → (B, embed_dim) (pooling medio de patches).
head(concat([x_jumbo, x_patches])) → (B, num_classes).
JumboBlock.forward(x, shared_jumbo_mlp):
Atención sobre todos los tokens.
x_jumbo = rearrange(x[:, :J], "b l d -> b (l d)") y x_jumbo += drop_path3(shared_jumbo_mlp(norm3(x_jumbo))) → solo los J tokens pasan por el MLP compartido (dimensión J*embed_dim).
x_patches += drop_path2(mlp(norm2(x_patches))) → solo los patches pasan por el MLP normal.
Recombina cat([x_jumbo, x_patches], dim=1).
JumboBlock.**init** elimina ls1/ls2 (LayerScale) y añade norm3 = LayerNorm(J\*embed_dim) y drop_path3. 2. Dependencias
Ya están en requirements.txt (Fase 1): torch==2.6.0, torchvision==0.21.0, timm==1.0.12, einops==0.8.0. No hay dependencias nuevas.

3. Estructura a programar en src/models.py
   Componente Origen Responsabilidad
   Attention(dim, num_heads, qkv_bias=True) vision_transformer.py Self-attention con scaled_dot_product_attention; soporte return_attn (para XAI futura).
   LayerScale(dim, init_values=1e-4) vision_transformer.py Escalado por capa (solo lo usa el Block estándar).
   Block(dim, num_heads, mlp_ratio=4.0, ...) vision_transformer.py Bloque ViT estándar (lo hereda JumboBlock).
   VisionTransformer(...) vision_transformer.py Backbone base (patch_embed, pos_embed, blocks, norm, head).
   JumboBlock(Block) jumbo.py Bloque Jumbo: atención total + MLP compartido sobre J tokens + MLP normal sobre patches.
   Jumbo(VisionTransformer) jumbo.py Sustituye CLS por jumbo_token, añade jumbo_mlp compartido y head embed_dim + J\*embed_dim → num_classes.
   resample_abs_pos_embed(...) vision_transformer.py Re-muestreo de pos_embed (solo si se necesitan resoluciones variables; opcional).
   JUMBO_CONFIGS / get_jumbo_config(size) adaptado de configs.py Dict con hiperparámetros por tamaño.
   build_jumbo(size="base", num_classes=2, pretrained_path=None, device=None) nuevo Factory que instancia el ViT base Jumbo y (opcionalmente) carga pesos preentrenados sin la head.
4. Adaptaciones clave
   4.1 Sustitución del token CLS por J tokens
   En Jumbo.**init** se crea self.jumbo*token = nn.Parameter(torch.zeros(1, J, embed_dim)) (inicializado con trunc_normal*(..., std=0.02)).
   No se crea cls_token (se elimina el concepto de token único).
   En forward_features se hace torch.cat([self.jumbo_token.expand(B, -1, -1), x], dim=1) en lugar de concatenar el CLS.
   4.2 MLP compartido
   self.jumbo_mlp = Mlp(in_features=J*embed_dim, hidden_features=4*J*embed_dim, act_layer=nn.GELU, drop=0).
   Es un único módulo (parámetro de nivel superior, no por-bloque) y se pasa como shared_jumbo_mlp a cada block(x, self.jumbo_mlp).
   En cada JumboBlock, norm3 = LayerNorm(J*embed_dim) normaliza los J tokens concatenados antes del MLP compartido.
   4.3 Head de clasificación a 2 clases
   self.head = nn.Linear(embed_dim + J*embed_dim, num_classes) con num_classes=2.
   Para base: in_features = 768 + 3*768 = 3072, out_features = 2.
   Inicialización fiel a Jumbo: head.weight ← 0, head.bias ← -log(num_classes) (= −0.693 para 2 clases).
   4.4 Limpieza del device (adaptación respecto al original)
   El original exige Jumbo(device, J, **kwargs) y llama a self.to(device) dentro del constructor. Se propone Jumbo(J, device=None, **kwargs) y mover a dispositivo solo si device is not None (el llamador decide), para no acoplar el modelo al hardware en la definición.
   4.5 Corrección de no_weight_decay
   El VisionTransformer original devuelve {"pos_embed", "cls_token"}; como Jumbo no tiene cls_token, se sobreescribe en Jumbo para devolver {"pos_embed", "jumbo_token"}.
   4.6 Carga de pesos preentrenados (transfer learning, opcional)
   El checkpoint jumbo_base.pth es un Jumbo completo con head de 1000 clases. Para 2 clases se cargará todo excepto head.weight y head.bias (el resto —patch_embed, pos_embed, jumbo_token, jumbo_mlp, blocks.\*, norm— es transferible).
   Helper build_jumbo(..., pretrained_path=...) hará state_dict = torch.load(path, map_location="cpu", weights_only=True); state_dict.pop("head.weight"); state_dict.pop("head.bias"); model.load_state_dict(state_dict, strict=False).
5. Configuración base (números concretos)
   Parámetro Valor
   img_size 224
   patch_size 16
   grid_size 14×14 = 196 patches
   in_chans 3
   embed_dim 768
   depth 12
   num_heads 12
   mlp_ratio 4.0
   drop_path_rate 0.1
   init_values 1e-4
   J 3
   jumbo_dim 3×768 = 2304
   jumbo_mlp Mlp(2304 → 9216 → 2304), GELU, drop=0
   head Linear(3072 → 2)
   num_classes 2 (af=0, cc=1)
6. Secuencia de implementación
   Crear src/models.py con docstring que enlace a cline_docs/plan_fase2.md.
   Portar en orden: Attention → LayerScale → Block → VisionTransformer (con resample_abs_pos_embed).
   Portar JumboBlock → Jumbo (con las adaptaciones 4.1–4.5).
   Añadir JUMBO_CONFIGS/get_jumbo_config (tamaños pico…base; base por defecto) y build_jumbo.
   Añadir bloque if **name** == "**main**": con smoke-test (igual convención que src/dataset.py).
   (Consistencia) Extender src/**init**.py para re-exportar perezosamente la API de src.models (mismo patrón PEP 562 que \_DATASET_API): p. ej. \_MODEL_API = ("Jumbo", "build_jumbo", "get_jumbo_config", "JUMBO_CONFIGS", ...).
7. Validación (al final, en Act mode)
   Smoke-test con env/bin/python -m src.models:

Construir model = build_jumbo("base", num_classes=2).
forward de torch.randn(2, 3, 224, 224) → logits (2, 2).
Verificar model.head.out_features == 2 y model.head.in_features == 3072.
Verificar model.jumbo_token.shape == (1, 3, 768) y que no exista cls_token en state_dict.
Verificar que model.jumbo_mlp es un único módulo compartido (no por bloque) y model.jumbo_mlp.fc1.in_features == 2304.
Verificar que el grafo es diferenciable (logits.sum().backward() sin error) y que no hay parámetros con gradientes NaN.
(Opcional) build_jumbo("base", num_classes=2, pretrained_path="jumbo_base.pth") carga sin error y descarta solo la head.
