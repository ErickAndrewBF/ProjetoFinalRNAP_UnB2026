#!/bin/bash
# run_q1_benchmarks.sh - Pipeline Q1 para Benchmarks Multiclase (CUB-200 y Cars-196)

PYTHON="env/bin/python"
DEVICE="cuda"
THREADS=4
PIN_MEMORY="--pin-memory"

# Benchmarks a recorrer: "NOMBRE_CORTO RUTA_DATOS NUM_CLASES"
DATASETS=(
    "CUB200 data/cub200_224 200"
    "Cars196 data/cars196_224 196"
)

# Arquitecturas a comparar en las tablas del Paper Q1: "ARCH SIZE LR"
MODELS=(
    "resnet50 base 1e-4"
    "vit_tiny tiny 1e-4"
    "vit_base base 5e-5"
    "jumbo small 1e-4"
)

EPOCHS_C=30
EPOCHS_S=30
PAIRS_PER_EPOCH=12000

COMPRESSORS=("zstd" "lzma" "bz2" "brotli" "zlib")
INFO_METRICS=("ncd")
CATEGORIZERS=("sax" "uniform" "ternary")
BINS=("16" "32" "64")
PCNN_K=10
PCNN_N_VALUES=("1" "2" "3")

echo "======================================================================="
echo " INICIANDO PIPELINE Q1: BENCHMARKS MULTICLASE (C vs CxS vs CxNCD)"
echo "======================================================================="

for DS_ENTRY in "${DATASETS[@]}"; do
    read -r DS_NAME DATA_ROOT NUM_CLASSES <<< "$DS_ENTRY"

    if [ ! -d "$DATA_ROOT/train" ]; then
        echo "[!] No se encontró $DATA_ROOT/train. Ejecuta primero scripts/download_and_prepare_benchmarks.py"
        continue
    fi

    for MODEL_ENTRY in "${MODELS[@]}"; do
        read -r ARCH SIZE LR <<< "$MODEL_ENTRY"

        BATCH_SIZE=32
        if [ "$ARCH" == "vit_base" ] || [ "$ARCH" == "resnet50" ] || [ "$SIZE" == "base" ]; then
            BATCH_SIZE=16
        fi

        EXPERIMENT_TAG="DS-${DS_NAME}_Arch-${ARCH}_Size-${SIZE}"
        OUT_DIR="outputs/Q1_${DS_NAME}/${EXPERIMENT_TAG}"
        OUT_CLS="${OUT_DIR}/train_classifier"
        OUT_COMP="${OUT_DIR}/train_comparator"
        OUT_RERANK="${OUT_DIR}/rerank_matrix"
        XAI_DIR="${OUT_DIR}/xai_visual"

        CLS_CKPT="${OUT_CLS}/checkpoints/best.pt"
        COMP_CKPT="${OUT_COMP}/checkpoints/best.pt"
        EMB_CACHE="${OUT_RERANK}/embeddings_cache.npz"

        echo -e "\n======================================================================="
        echo " EXPERIMENTO Q1: $EXPERIMENT_TAG ($NUM_CLASSES clases)"
        echo "======================================================================="

        # ---------------------------------------------------------------------
        # 1. ENTRENAR CLASIFICADOR C (Con pesos ImageNet si es timm, sin val)
        # ---------------------------------------------------------------------
        if [ -f "$CLS_CKPT" ]; then
            echo "---> [Omitido] Clasificador C ya entrenado."
        else
            PRETRAINED_FLAG=""
            if [ "$ARCH" != "jumbo" ]; then
                PRETRAINED_FLAG="--pretrained"
            fi
            echo "---> [Entrenando] Clasificador C ($ARCH, Clases=$NUM_CLASSES, Batch=$BATCH_SIZE)..."
            $PYTHON scripts/train_classifier.py \
                --data-root $DATA_ROOT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                --batch-size $BATCH_SIZE --num-workers $THREADS $PIN_MEMORY \
                --sampler-mode none --no-use-val $PRETRAINED_FLAG \
                --epochs $EPOCHS_C --lr $LR --weight-decay 0.05 --warmup-epochs 5 \
                --scheduler cosine --monitor train_loss --device $DEVICE \
                --output-dir $OUT_CLS
        fi

        if [ ! -f "$CLS_CKPT" ]; then
            echo "[ERROR] No se generó $CLS_CKPT. Saltando $EXPERIMENT_TAG."
            continue
        fi

        # ---------------------------------------------------------------------
        # 2. ENTRENAR COMPARADOR S (Con Hard Negatives Q=10 del Paper 1)
        # ---------------------------------------------------------------------
        if [ -f "$COMP_CKPT" ]; then
            echo "---> [Omitido] Comparador S ya entrenado."
        else
            echo "---> [Entrenando] Comparador S (Hard Negatives Q=10, Pares/época=$PAIRS_PER_EPOCH)..."
            $PYTHON scripts/train_comparator.py \
                --classifier-ckpt $CLS_CKPT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                --data-root $DATA_ROOT --no-use-val \
                --pair-sampling hard --top-q 10 --pairs-per-epoch $PAIRS_PER_EPOCH \
                --comparator-hidden 1024 --cross-attn-depth 2 \
                --batch-size $BATCH_SIZE --num-workers $THREADS $PIN_MEMORY \
                --epochs $EPOCHS_S --lr 1e-4 --scheduler cosine --monitor train_loss --device $DEVICE \
                --output-dir $OUT_COMP
        fi

        # ---------------------------------------------------------------------
        # 3. EXTRAER CACHE DE EMBEDDINGS (.npz)
        # ---------------------------------------------------------------------
        if [ ! -f "$EMB_CACHE" ]; then
            echo "---> Extrayendo Embeddings de $DS_NAME..."
            $PYTHON scripts/run_reranking.py \
                --classifier-ckpt $CLS_CKPT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                --data-root $DATA_ROOT --batch-size $BATCH_SIZE --num-workers $THREADS --device $DEVICE \
                --rerank none --save-embeddings \
                --output-dir ${OUT_RERANK}/_cache

            if [ -f "${OUT_RERANK}/_cache/embeddings.npz" ]; then
                mv ${OUT_RERANK}/_cache/embeddings.npz $EMB_CACHE
                rm -rf ${OUT_RERANK}/_cache
            else
                echo "[ERROR FATAL] Falló la extracción de embeddings en $EXPERIMENT_TAG."
                continue
            fi
        else
            echo "---> [Omitido] Caché de embeddings ya existe."
        fi

        # ---------------------------------------------------------------------
        # 4. EVALUAR RED S (C x S) Y GENERAR EXPLICABILIDAD (XAI)
        # ---------------------------------------------------------------------
        if [ -f "$COMP_CKPT" ]; then
            echo "---> Evaluando Red S con PCNN (Top-K=$PCNN_K)..."
            for N in "${PCNN_N_VALUES[@]}"; do
                if [ ! -f "${OUT_RERANK}/S_K${PCNN_K}_vecinos${N}/metrics.json" ]; then
                    $PYTHON scripts/run_reranking.py \
                        --classifier-ckpt $CLS_CKPT --comparator-ckpt $COMP_CKPT \
                        --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                        --data-root $DATA_ROOT --load-embeddings $EMB_CACHE \
                        --similarity-engine comparator_s \
                        --knn-backend auto --knn-metric cosine \
                        --k-values 1,3,5,10 --n-candidates 20 \
                        --rerank pcnn --pcnn-k $PCNN_K --pcnn-n $N \
                        --cpu-threads $THREADS --device $DEVICE \
                        --output-dir ${OUT_RERANK}/S_K${PCNN_K}_vecinos${N} > /dev/null 2>&1
                fi
            done

            if [ ! -d "$XAI_DIR" ] || [ -z "$(ls -A $XAI_DIR/*.png 2>/dev/null)" ]; then
                echo "---> XAI: Generando 5 mapas de calor de Atención Cruzada..."
                $PYTHON scripts/visualize_attention.py \
                    --comparator-ckpt $COMP_CKPT --arch $ARCH --size $SIZE \
                    --data-root $DATA_ROOT --num-pairs 5 --random --device $DEVICE \
                    --output-dir $XAI_DIR
            fi
        fi

        # ---------------------------------------------------------------------
        # 5. EVALUAR MOTOR DE COMPRESIÓN INFORMACIONAL (C x NCD)
        # ---------------------------------------------------------------------
        echo "---> Evaluando Compresión Informacional (C x NCD, Top-K=$PCNN_K)..."
        for COMP in "${COMPRESSORS[@]}"; do
            for METRIC in "${INFO_METRICS[@]}"; do
                for CAT in "${CATEGORIZERS[@]}"; do
                    LOCAL_BINS=("${BINS[@]}")
                    if [ "$CAT" == "ternary" ]; then
                        LOCAL_BINS=("3")
                    fi
                    for B in "${LOCAL_BINS[@]}"; do
                        for N in "${PCNN_N_VALUES[@]}"; do
                            TAG="${COMP}_${METRIC}_${CAT}${B}_K${PCNN_K}_vecinos${N}_linear"
                            if [ ! -f "${OUT_RERANK}/NCD_${TAG}/metrics.json" ]; then
                                echo "      -> Calculando $TAG"
                                $PYTHON scripts/run_reranking.py \
                                    --classifier-ckpt $CLS_CKPT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                                    --data-root $DATA_ROOT --load-embeddings $EMB_CACHE \
                                    --similarity-engine compression \
                                    --compressor $COMP --metric $METRIC \
                                    --categorizer $CAT --n-bins $B \
                                    --affinity-mapping linear --affinity-tau 1.0 --calibrate-tau none \
                                    --knn-backend auto --knn-metric cosine \
                                    --k-values 1,3,5,10 --n-candidates 20 \
                                    --rerank pcnn --pcnn-k $PCNN_K --pcnn-n $N \
                                    --cpu-threads $THREADS \
                                    --output-dir ${OUT_RERANK}/NCD_${TAG} > /dev/null 2>&1
                            fi
                        done
                    done
                done
            done
        done

        # ---------------------------------------------------------------------
        # 6. TABLAS Y GRÁFICOS CONSOLIDADOS
        # ---------------------------------------------------------------------
        echo "---> Consolidando tablas y gráficas para $EXPERIMENT_TAG..."
        $PYTHON scripts/evaluate_experiments.py --outputs-dir $OUT_RERANK --quiet
        $PYTHON scripts/plot_comparison.py --csv ${OUT_RERANK}/summary_evaluation.csv --output ${OUT_DIR}/plot_accuracy.png --top-n 15
    done
done

echo "======================================================================="
echo " PIPELINE Q1 FINALIZADO. Revisa outputs/Q1_CUB200 y outputs/Q1_Cars196"
echo "======================================================================="