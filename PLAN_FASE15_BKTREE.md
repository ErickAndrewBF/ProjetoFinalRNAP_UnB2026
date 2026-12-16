# Plan Fase 15: Integración de BK-Tree por Clase (FAISS vs. BK-Tree) y Secuenciales

## Restricciones de Entorno y Almacenamiento (OBLIGATORIAS)
1. **Todo dentro del NAS del proyecto (`/mnt/nas/erick/ProjetoFinalRNAP_UnB2026`):**
   - **PROHIBIDO** escribir, instalar, crear cachés o archivos temporales en `$HOME` (`~`) o `/tmp`.
   - Crear y usar un directorio temporal local si hace falta: `export TMPDIR="/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/.tmp"` y `mkdir -p "$TMPDIR"`.
   - Para `pytest`, usar siempre caché local dentro del proyecto: `-o cache_dir=/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/.pytest_cache`.
2. **Entorno virtual exclusivo:**
   - Ejecutar TODO con `/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/env/bin/python` y `/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/env/bin/pytest`.
   - No instalar paquetes nuevos salvo necesidad estricta; si se requiriera, usar `PIP_CACHE_DIR=/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/.pip_cache` y el `pip` del `env/` local.
3. **Cero cambios en C++/Cython:**
   - **NO** modificar ningún archivo dentro de `src/cbnn/extensions/` ni `src/cbnn/cpp_core/`.
   - Consumir únicamente la fachada pública en `src.cbnn` (`create_bktree`, `AVAILABLE_BKTREES`, `SEQUENTIAL_REGISTRY`, `AVAILABLE_SEQUENTIALS`, `CompressionScorer`).
4. **Compatibilidad total con los scripts `.sh` existentes:**
   - No romper `run_q1_benchmarks.sh` ni `run_q1_flies_noval.sh`. El comportamiento por defecto debe seguir siendo `faiss` (`--index-backend faiss`).
5. **Manejo escalonado de errores (arreglar lo trivial, detenerse en lo complejo):**
   - **Errores triviales (puedes corregirlos tú mismo y seguir):** errores menores y locales dentro de los archivos Python nuevos o editados en esta Fase 15 (por ejemplo: un `import` faltante, un *typo* en nombre de variable/argumento, conversión de tipo `int`/`float`, o ajuste menor de ruta dentro del proyecto) que **no** requieran tocar C++/Cython ni cambiar la arquitectura del plan. Corrígelos, vuelve a validar el paso y anota el arreglo en `cline_docs/estado_fase15_bktree.md`.
   - **Errores complejos o estructurales (DETENTE y avísame):** fallos en binarios `.so` / Cython / *segmentation fault*, errores de memoria o hilos en C++, incompatibilidades en el formato de los `embeddings_cache.npz` existentes, tests que fallen por lógica de negocio o cualquier problema que requiera modificar archivos fuera del alcance del plan. En ese caso, **NO** improvises *workarounds*: detente de inmediato, repórtame (a) subfase y paso exacto, (b) comando ejecutado y (c) *traceback*/error completo, y espera mi confirmación para verificar y continuar.

6. **Bitácora continua de progreso (`cline_docs/estado_fase15_bktree.md`):**
   - Al completar cada subfase (`15.1`, `15.2`, `15.3`, `15.4`), actualiza `cline_docs/estado_fase15_bktree.md` con:
     - Estado actual (`COMPLETADO`, `EN PROGRESO` o `BLOQUEADO`).
     - Archivos creados o modificados (con breve descripción).
     - Errores triviales detectados y cómo se corrigieron.
     - Comandos ejecutados y métricas/salidas clave obtenidas.
     - Siguiente paso pendiente exacto (para poder retomar sin pérdida de contexto si se agotan los créditos).

---

## Subfase 15.1 — Implementar `BKTreeClassIndex` en `src/cbnn/bktree_search.py`
Crear la clase `BKTreeClassIndex` que construye **1 BK-Tree independiente por cada clase**:
- **Parámetros de entrada:**
  - `compressor_name: str` (validado contra `AVAILABLE_BKTREES`).
  - `distance_metric: str = "ncd"` (`ncd`, `cdm`, `clm`).
  - `top_n: int = 1` (número de vecinos a recuperar por clase, soporta cualquier `n >= 1`).
  - `num_threads: int = 1` (hilos internos por árbol en C++).
  - `seed: int = 42` (barajado determinista en `fit`).
- **`fit(train_texts, train_labels)`:**
  - Agrupar las cadenas discretizadas por `class_id`.
  - Para cada clase `c`, instanciar `create_bktree(compressor_name, distance_metric, top_k=min(top_n, len(class_indices)), num_threads=num_threads)` pasando como `train_labels` los **`sample_idx` globales** del conjunto de entrenamiento y `seed=seed`.
  - Permitir construcción concurrente de los árboles por clase (`ThreadPoolExecutor`) para acelerar datasets multiclase (ej. CUB-200: 200 árboles de ~30 nodos).
- **`search_class(query_text, class_id)`:**
  - Consultar el BK-Tree de `class_id` usando **`tree.predict_neighbors(query_text)`**, devolviendo la lista completa de hasta `top_n` índices globales `sample_idx` (conservando 100 % la explicabilidad visual).
  - Calcular las distancias exactas `(query_text, train_texts[sample_idx])` con `CompressionScorer` para obtener las afinidades `A_NCD` y promediarlas sobre los `top_n` vecinos (igual que en el flujo PCNN con FAISS).
- Incluir un `run_smoke_test()` en `src/cbnn/bktree_search.py` que valide `fit` y `search_class` para `top_n=1` y `top_n=3`, con `num_threads=1` y `num_threads=4`, en un dataset sintético de 3 clases.

---

## Subfase 15.2 — Integrar `--index-backend {faiss,bktree}` en `scripts/run_reranking.py`
- Añadir los argumentos CLI (sin alterar los defaults actuales):
  - `--index-backend {faiss,bktree}` (default: `faiss`).
  - `--bktree-threads <int>` (default: `4`).
- Flujo cuando `--index-backend bktree`:
  1. Cargar los embeddings desde `--load-embeddings` (o extraerlos si no hay caché) y discretizar `train` y `query` con `DeepEmbeddingCategorizer`.
  2. Construir `BKTreeClassIndex` sobre `train` (registrar `index_build_seconds`).
  3. Para cada consulta `x`, tomar las **Top-K clases** predichas por `C(x)` (`--pcnn-k`), consultar únicamente esos `K` árboles en `BKTreeClassIndex` para recuperar los `--pcnn-n` vecinos por clase, calcular `A_NCD` con `CompressionScorer` (respetando `--metric`, `--affinity-mapping`, `--affinity-tau`, `--calibrate-tau`) y multiplicar `C(x, c) * A_NCD`.
  4. Registrar `index_backend`, `index_build_seconds` y `rerank_seconds` en `metrics.json` / `compression.json` manteniendo el esquema compatible con `scripts/evaluate_experiments.py`.
- Verificar que los 4 algoritmos secuenciales (`AVAILABLE_SEQUENTIALS`: `levenshtein`, `damerau_levenshtein`, `jaro_winkler`, `simon_white`) puedan ejecutarse limpiamente con `--index-backend faiss` (y lanzar un mensaje claro si alguien intenta usarlos con `--index-backend bktree`, ya que BK-Tree solo soporta `AVAILABLE_BKTREES`).

---

## Subfase 15.3 — Pruebas unitarias (CPU, sin GPU)
- Crear `tests/test_bktree_search.py` verificando:
  1. Reproducibilidad determinista (`seed=42`) de `BKTreeClassIndex`.
  2. Recuperación exacta de `sample_idx` para `top_n=1` y `top_n=3` (serial y paralelo con `snappy`).
  3. Integración completa de `scripts/run_reranking.py --index-backend bktree` sobre un caché sintético pequeño (verificando que genera `metrics.json` y `compression.json` válidos).
- Ejecutar:
  ```bash
  TMPDIR=/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/.tmp \
  /mnt/nas/erick/ProjetoFinalRNAP_UnB2026/env/bin/pytest \
  -o cache_dir=/mnt/nas/erick/ProjetoFinalRNAP_UnB2026/.pytest_cache \
  tests/test_bktree_search.py

## Subfase 15.4 — Script de benchmark FAISS vs. BK-Tree sobre cachés existentes
- Crear `scripts/benchmark_faiss_vs_bktree.py` que reutilice los `embeddings_cache.npz` ya existentes en:
  - outputs/Q1_CUB200/
  - outputs/Q1_Cars196/
  - outputs/Q1_Dogs120/
  - outputs/Q1_Flies_Jumbo_Val_Clean/ (solo experimentos Samp-none)
- Sin reentrenar modelos en GPU, comparar lado a lado para compresores clave (snappy, lz4, zstd, huff0, lzav) y métricas (ncd, cdm, clm):
  - Base C, C x k-NN, FAISS + NCD y BK-Tree + NCD (pcnn_n en {1, 3}).
- Guardar los resultados consolidados dentro de `outputs/benchmark_faiss_vs_bktree/` en formato CSV y Markdown (incluyendo Top-1 accuracy, `index_build_seconds` y `rerank_seconds`). 