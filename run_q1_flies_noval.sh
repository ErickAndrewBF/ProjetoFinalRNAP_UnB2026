#!/bin/bash
# run_q1_flies_noval.sh - Ablación Completa de Moscas SIN Validación (100% s1+s2 en train)

PYTHON="env/bin/python"
DEVICE="cuda"
THREADS=4
PIN_MEMORY="--pin-memory"
NUM_CLASSES=2

# Compara el impacto de tu algoritmo de segmentación frente a las fotos crudas
FLY_DATASETS=(
    "Segmented data/processed_no_val"
    "Unsegmented data/processed_sin_segmentar_no_val"
)

SAMPLERS=("mst" "none")

# Formato: "ARCH SIZE PRETRAINED_MODE LR"
# PRETRAINED_MODE: " scratch" (--no-pretrained) o "imagenet" (--pretrained)
MODELS=(
    "jumbo tiny scratch 1e-4"
    "jumbo small scratch 1e-4"
    "jumbo base scratch 1e-4"
    "vit_tiny tiny scratch 1e-4"
    "vit_tiny tiny imagenet 1e-4"
    "resnet50 base imagenet 1e-4"
)

EPOCHS_C=30
EPOCHS_S=30

COMPRESSORS=("zstd" "lzma" "bz2" "brotli" "zlib")
INFO_METRICS=("ncd")
CATEGORIZERS=("sax" "uniform" "ternary")
BINS=("16" "32" "64")
PCNN_K=2
PCNN_N_VALUES=("1" "3" "5" "7")

echo "======================================================================="
echo " INICIANDO ABLACIÓN Q1 MOSCAS (Sin Val: Seg vs No-Seg | MST vs None)"
echo "======================================================================="

for DS_ENTRY in "${FLY_DATASETS[@]}"; do
    read -r SEG_TAG DATA_ROOT <<< "$DS_ENTRY"

    if [ ! -d "$DATA_ROOT/train" ]; then
        echo "[!] No existe '$DATA_ROOT/train'. Genéralo primero desde el Notebook con INCLUIR_VALIDACION=False."
        continue
    fi

    for SAMPLER in "${SAMPLERS[@]}"; do
        for MODEL_ENTRY in "${MODELS[@]}"; do
            read -r ARCH SIZE PRETRAIN_MODE LR <<< "$MODEL_ENTRY"

            BATCH_SIZE=32
            if [ "$ARCH" == "resnet50" ] || [ "$SIZE" == "small" ] || [ "$SIZE" == "base" ]; then
                BATCH_SIZE=16
            fi

            PRETRAIN_FLAG="--no-pretrained"
            MODE_SUFFIX="Scratch"
            if [ "$PRETRAIN_MODE" == "imagenet" ]; then
                PRETRAIN_FLAG="--pretrained"
                MODE_SUFFIX="Pretrained"
            fi

            EXPERIMENT_TAG="Data-${SEG_TAG}_Arch-${ARCH}-${MODE_SUFFIX}_Samp-${SAMPLER}_Size-${SIZE}"
            OUT_DIR="outputs/Q1_Flies_NoVal/${EXPERIMENT_TAG}"
            OUT_CLS="${OUT_DIR}/train_classifier"
            OUT_COMP="${OUT_DIR}/train_comparator"
            OUT_RERANK="${OUT_DIR}/rerank_matrix"
            XAI_DIR="${OUT_DIR}/xai_visual"

            CLS_CKPT="${OUT_CLS}/checkpoints/best.pt"
            COMP_CKPT="${OUT_COMP}/checkpoints/best.pt"
            EMB_CACHE="${OUT_RERANK}/embeddings_cache.npz"

            echo -e "\n======================================================================="
            echo " MOSCAS (NO-VAL): $EXPERIMENT_TAG"
            echo "======================================================================="

            # -----------------------------------------------------------------
            # 1. ENTRENAR CLASIFICADOR C (Sin carpeta val, monitor=train_loss)
            # -----------------------------------------------------------------
            if [ -f "$CLS_CKPT" ]; then
                echo "---> [Omitido] Clasificador C ya entrenado."
            else
                echo "---> [Entrenando] Clasificador C ($ARCH - $MODE_SUFFIX, Sampler=$SAMPLER)..."
                $PYTHON scripts/train_classifier.py \
                    --data-root $DATA_ROOT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                    --batch-size $BATCH_SIZE --num-workers $THREADS $PIN_MEMORY \
                    --sampler-mode $SAMPLER --no-use-val $PRETRAIN_FLAG \
                    --epochs $EPOCHS_C --lr $LR --weight-decay 0.05 --warmup-epochs 5 \
                    --scheduler cosine --monitor train_loss --device $DEVICE \
                    --output-dir $OUT_CLS
            fi

            if [ ! -f "$CLS_CKPT" ]; then
                echo "[ERROR] Faltan pesos de C en $EXPERIMENT_TAG. Saltando."
                continue
            fi

            # -----------------------------------------------------------------
            # 2. ENTRENAR COMPARADOR S (Hard Negatives Q=5)
            # -----------------------------------------------------------------
            if [ -f "$COMP_CKPT" ]; then
                echo "---> [Omitido] Comparador S ya entrenado."
            else
                echo "---> [Entrenando] Comparador S (Hard Mining)..."
                $PYTHON scripts/train_comparator.py \
                    --classifier-ckpt $CLS_CKPT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                    --data-root $DATA_ROOT --no-use-val \
                    --pair-sampling hard --top-q 5 \
                    --comparator-hidden 1024 --cross-attn-depth 2 \
                    --batch-size $BATCH_SIZE --num-workers $THREADS $PIN_MEMORY \
                    --epochs $EPOCHS_S --lr 1e-4 --scheduler cosine --monitor train_loss --device $DEVICE \
                    --output-dir $OUT_COMP
            fi

            # -----------------------------------------------------------------
            # 3. EXTRAER CACHE DE EMBEDDINGS (.npz)
            # -----------------------------------------------------------------
            if [ ! -f "$EMB_CACHE" ]; then
                echo "---> Extrayendo Embeddings..."
                $PYTHON scripts/run_reranking.py \
                    --classifier-ckpt $CLS_CKPT --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                    --data-root $DATA_ROOT --batch-size $BATCH_SIZE --num-workers $THREADS --device $DEVICE \
                    --rerank none --save-embeddings \
                    --output-dir ${OUT_RERANK}/_cache

                if [ -f "${OUT_RERANK}/_cache/embeddings.npz" ]; then
                    mv ${OUT_RERANK}/_cache/embeddings.npz $EMB_CACHE
                    rm -rf ${OUT_RERANK}/_cache
                else
                    echo "[ERROR FATAL] No se pudo extraer embeddings en $EXPERIMENT_TAG."
                    continue
                fi
            else
                echo "---> [Omitido] Embeddings ya extraídos."
            fi

            # -----------------------------------------------------------------
            # 4. EVALUAR RED S (C x S) Y EXPLICABILIDAD (XAI)
            # -----------------------------------------------------------------
            if [ -f "$COMP_CKPT" ]; then
                echo "---> Evaluando Red S con PCNN..."
                for N in "${PCNN_N_VALUES[@]}"; do
                    if [ ! -f "${OUT_RERANK}/S_vecinos${N}/metrics.json" ]; then
                        $PYTHON scripts/run_reranking.py \
                            --classifier-ckpt $CLS_CKPT --comparator-ckpt $COMP_CKPT \
                            --arch $ARCH --size $SIZE --num-classes $NUM_CLASSES \
                            --data-root $DATA_ROOT --load-embeddings $EMB_CACHE \
                            --similarity-engine comparator_s \
                            --knn-backend auto --knn-metric cosine \
                            --k-values 1,3,5,10 --n-candidates 20 \
                            --rerank pcnn --pcnn-k $PCNN_K --pcnn-n $N \
                            --cpu-threads $THREADS --device $DEVICE \
                            --output-dir ${OUT_RERANK}/S_vecinos${N} > /dev/null 2>&1
                    fi
                done

                if [ ! -d "$XAI_DIR" ] || [ -z "$(ls -A $XAI_DIR/*.png 2>/dev/null)" ]; then
                    echo "---> XAI: Generando 5 mapas de calor..."
                    $PYTHON scripts/visualize_attention.py \
                        --comparator-ckpt $COMP_CKPT --arch $ARCH --size $SIZE \
                        --data-root $DATA_ROOT --num-pairs 5 --random --device $DEVICE \
                        --output-dir $XAI_DIR
                fi
            fi

            # -----------------------------------------------------------------
            # 5. EVALUAR COMPRESIÓN INFORMACIONAL (C x NCD)
            # -----------------------------------------------------------------
            echo "---> Evaluando Matriz de Compresión (C x NCD)..."
            for COMP in "${COMPRESSORS[@]}"; do
                for METRIC in "${INFO_METRICS[@]}"; do
                    for CAT in "${CATEGORIZERS[@]}"; do
                        LOCAL_BINS=("${BINS[@]}")
                        if [ "$CAT" == "ternary" ]; then
                            LOCAL_BINS=("3")
                        fi
                        for B in "${LOCAL_BINS[@]}"; do
                            for N in "${PCNN_N_VALUES[@]}"; do
                                TAG="${COMP}_${METRIC}_${CAT}${B}_vecinos${N}_linear"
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

            # -----------------------------------------------------------------
            # 6. TABLAS Y GRÁFICOS (General + Por Clase af/cc)
            # -----------------------------------------------------------------
            echo "---> Actualizando reportes y gráficas para $EXPERIMENT_TAG..."
            $PYTHON scripts/evaluate_experiments.py --outputs-dir $OUT_RERANK --quiet
            $PYTHON scripts/plot_comparison.py --csv ${OUT_RERANK}/summary_evaluation.csv --output ${OUT_DIR}/plot_accuracy.png --top-n 15
            $PYTHON scripts/plot_comparison.py --mode grouped --csv ${OUT_RERANK}/summary_evaluation.csv --output ${OUT_DIR}/plot_classes.png --top-n 15
        done
    done
done

echo "======================================================================="
echo " ABLACIÓN MOSCAS SIN-VAL FINALIZADA. Revisa outputs/Q1_Flies_NoVal/"
echo "======================================================================="