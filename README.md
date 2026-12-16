# Classificação Visual Fina de Pragas Agrícolas com *Vision Transformers* Eficientes, Balanceamento Condicional e *Re-ranking* Livre de Parâmetros por Compressão

**Projeto Final — Redes Neurais e Aprendizado Profundo (RNAP) · PPGI/UnB · 2026/2**
**Autor:** Erick Andrew Bustamante Flores

- 📦 **Repositório:** https://github.com/ErickAndrewBF/ProjetoFinalRNAP_UnB2026
- 🖥️ **Apresentação interativa (GitHub Pages):** https://erickandrewbf.github.io/ProjetoFinalRNAP_UnB2026/
- 📂 **Apresentação local:** [`docs/index.html`](docs/index.html)

---

## 1. Resumo

Este projeto aborda a **classificação visual fina** de duas moscas-das-frutas de importância quarentenária, *Anastrepha fraterculus* e *Ceratitis capitata*, a partir de **975 micrografias** obtidas em estereomicroscópio Leica EZ4 (**689** *A. fraterculus* vs. **286** *C. capitata*). O acervo é pequeno, desbalanceado e sujeito a **atalhos ópticos de captura** (vinheta circular da ocular, fundo preto, reflexos especulares), o que motiva o uso de imagens **segmentadas**.

Combinamos três linhas de referência e propomos uma etapa de *re-ranking* sem treino:

| Componente | Referência | Papel no projeto |
|---|---|---|
| **ViT + Jumbo Token** | *Jumbo* (ICLR 2026) | Codificador/classificador **C**: token global largo (J·D), fatiado em J subtokens na MHSA e reagrupado numa FFN compartilhada. |
| **FG-CCDB / MST** | ICLR 2026 | Regime de amostragem `mst`: sobreajuste inicial em subconjuntos → matriz de confusão discreta → pesos de reponderação, sem rótulos manuais de viés. |
| **PCNN** | ICLR 2026 | *Re-ranking* por vizinhos das classes Top-K (`FAISS`) com comparador neural **S**: p(c) ∝ C(x,c) × S(x, n<sub>c</sub>). |
| **C × NCD (proposto)** | — | Substitui **S** por uma afinidade baseada na **distância de compressão normalizada** (NCD) entre *embeddings* discretizados: **0 parâmetros treináveis adicionais**. |

### Arquitetura C × NCD

```mermaid
flowchart LR
    X["Micrografia x"] --> C["Codificador C<br/>ViT + Jumbo"]
    C --> P["C(x,c)<br/>probabilidades"]
    C -. "cabeça removida" .-> Z["vetor latente z(x)"]
    Z --> D["Discretização sem treino q(·)<br/>SAX / Uniform / Ternary"]
    F["FAISS: vizinho nn_c<br/>das classes Top-K"] --> D
    D --> K["Compressor sem perdas Z(·)<br/>Snappy, LZAV, Zstd, Huff0, LZ4, Zlib"]
    K --> N["NCD(x, nn) → afinidade A_NCD"]
    N --> S["ŝ(x, c) = C(x, c) · A_NCD(x, nn_c)"]
    P --> S
```

Denotando u = q(z(x)) e v = q(z(nn)), com Z(·) sendo o tamanho em bytes da saída comprimida e ‖ a concatenação, tem-se NCD(x, nn) = [Z(u ‖ v) − min(Z(u), Z(v))] / max(Z(u), Z(v)). A afinidade A<sub>NCD</sub>(x, nn<sub>c</sub>) ∈ (0, 1] é obtida via mapeamento `exp` (com τ calibrado) ou `linear`.

---

## 2. Resultados (fonte única: `outputs/Q1_Flies_Consolidated/`)

Todos os números abaixo provêm exclusivamente de
[`consolidated_best_per_exp.csv`](outputs/Q1_Flies_Consolidated/consolidated_best_per_exp.csv) e
[`consolidated_top3_ncd_per_exp.csv`](outputs/Q1_Flies_Consolidated/consolidated_top3_ncd_per_exp.csv).
Acurácia Top-1 no teste (%) da melhor configuração de cada método por experimento; tempos = `pcnn_seconds` do *re-ranking*.

| Dados | Arq. | Treino | Amostragem | Tam. | C | C×kNN | C×S_frozen | C×S_finetuned | C×NCD | t(S_frozen) | t(S_ft) | t(NCD) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Segmented | jumbo | Pretrained | mst | nano | 100,00 | 100,00 | — | 100,00 | — | — | 3,23 s | — |
| Segmented | jumbo | Pretrained | mst | pico | 100,00 | 100,00 | — | 100,00 | — | — | 3,25 s | — |
| Segmented | jumbo | Pretrained | none | pico | 100,00 | 100,00 | — | 100,00 | — | — | 3,39 s | — |
| Segmented | jumbo | Scratch | mst | nano | 79,29 | 85,35 | 82,83 | 90,40 | **82,83** | 3,42 s | 3,25 s | 0,07 s |
| Segmented | jumbo | Scratch | mst | pico | 68,18 | 88,38 | 72,22 | 91,41 | **78,79** | 9,95 s | 3,41 s | 0,05 s |
| Segmented | jumbo | Scratch | mst | small | 76,77 | 84,85 | — | 92,93 | — | — | 3,47 s | — |
| Segmented | jumbo | Scratch | mst | tiny | 68,69 | 86,36 | 77,27 | 96,46 | **76,77** | 4,65 s | 11,61 s | 0,08 s |
| Segmented | jumbo | Scratch | none | base | 85,35 | 90,40 | 86,36 | — | — | 3,29 s | — | — |
| Segmented | jumbo | Scratch | none | nano | 86,36 | 87,88 | 87,37 | 93,43 | **88,38** | 4,80 s | 4,09 s | 0,04 s |
| Segmented | jumbo | Scratch | none | pico | 86,36 | 89,90 | 87,88 | 95,45 | **89,39** | 3,33 s | 3,39 s | 0,04 s |
| Segmented | jumbo | Scratch | none | small | 88,38 | 88,89 | 88,89 | 96,46 | **89,39** | 5,12 s | 4,21 s | 0,14 s |
| Segmented | jumbo | Scratch | none | tiny | 84,34 | 88,89 | 85,35 | 95,45 | **89,90** | 3,14 s | 4,07 s | 0,10 s |
| Segmented | resnet18 | Scratch | mst | base | 99,49 | 99,49 | 99,49 | 100,00 | **99,49** | 1,85 s | 1,92 s | 0,05 s |
| Segmented | resnet18 | Scratch | none | base | 99,49 | 99,49 | 99,49 | 100,00 | **99,49** | 1,79 s | 1,64 s | 0,05 s |
| Segmented | vit | Scratch | mst | base | 77,27 | 89,39 | — | 98,48 | — | — | 2,70 s | — |
| Segmented | vit | Scratch | mst | small | 81,82 | 91,41 | — | 94,95 | — | — | 2,63 s | — |
| Segmented | vit | Scratch | mst | tiny | 72,22 | 86,36 | 80,81 | 92,42 | **81,82** | 3,05 s | 2,51 s | 0,03 s |
| Segmented | vit | Scratch | none | tiny | 93,43 | 93,43 | 94,95 | 94,44 | **94,44** | 3,91 s | 2,66 s | 0,04 s |
| Unsegmented | vit | Scratch | mst | tiny | 26,26 | 26,26 | 26,26 | 26,26 | **74,24** | 3,18 s | 2,51 s | 0,06 s |

“—” indica combinação não executada ou não presente no CSV consolidado.

### Síntese

1. **C × NCD vs. C × S<sub>frozen</sub> (regime `none`, Jumbo do zero, segmentado):** C × NCD supera S<sub>frozen</sub> em todos os tamanhos com NCD (+0,51 a +4,55 p.p.) e a base C (+1,01 a +5,56 p.p.), **sem treinar comparador**, com *re-ranking* em 0,04–0,14 s contra 3,14–5,12 s de S<sub>frozen</sub>. Na ViT-Tiny (`none`), S<sub>frozen</sub> (94,95%) fica acima de NCD (94,44%).
2. **C × S<sub>finetuned</sub>** obtém a maior acurácia Top-1 no Jumbo/`none` (93,43%–96,46%), mas exige treino extra do comparador e 3,39–4,21 s de *re-ranking*.
3. **Regime `mst`:** eleva a acurácia de *C. capitata* para 94,2%–100,0% com os *re-rankers* do Jumbo, mas reduz a de *A. fraterculus* (C × NCD: 86,3%–90,4% → 69,9%–78,8%) e a base C (84,3%–86,4% → 68,2%–79,3% nos tamanhos pico/nano/tiny; small: 88,38% → 76,77%) neste acervo pequeno.
4. **Escala do acervo:** com 975 micrografias, a ViT-Tiny alcança 93,43% (base) / 94,44% (NCD), acima do Jumbo treinado do zero — hipótese: menor tamanho e menor risco de sobreajuste inicial. `Pretrained` (Jumbo) e `ResNet-18` saturam (99,49%–100%) em imagens segmentadas.
5. **Segmentação é essencial:** em imagens não segmentadas a ViT-Tiny colapsa para 26,26% (C, S<sub>frozen</sub> e S<sub>finetuned</sub> predizem apenas *C. capitata*). C × NCD chega a 74,24%, porém com apenas 23,08% em *C. capitata*.

Configurações NCD no Top-3 (`consolidated_top3_ncd_per_exp.csv`, 36 linhas = 12 experimentos × 3): compressor `snappy` em 17/36 (seguido de `huff0` 7, `zstd` 5, `lz4` 4, `lzav` 2, `zlib` 1); discretização `sax` em 21/36 (`sax32` 9, `sax64` 8, `sax16` 4), `uniform` em 9/36 e `ternary3` em 6/36; mapeamento `exp` em 29/36.

---

## 3. Apresentação interativa (`docs/`)

Aplicação web estática e autocontida (funciona offline e no GitHub Pages):

- **Fluxo de defesa (5 min):** Capa + 4 slides principais, avançando com `Espaço` / `→` ou clique (`←` volta).
  1. Problema e Acervo · 2. Referências em 3 passos · 3. Proposta C × NCD (animação SVG em 6 passos + gráficos `none`/`mst` gerados dos CSVs) · 4. Conclusões (grade 2×2) e QR Code.
- **Parte 5 / Apêndice Estendido** (botão na barra superior ou tecla `A`): aprofundamentos em Jumbo Token, FG-CCDB/MST, PCNN + FAISS + S, animação estendida C × NCD com seletor de experimento, e explorador das tabelas dos CSVs.
- Atalhos: `F` tela cheia, `T` reinicia o cronômetro (clique no cronômetro para iniciar/pausar), `0`–`5` salta para o slide, `Esc` sai do apêndice.

### Como abrir localmente

```bash
# opção 1: abrir diretamente no navegador
xdg-open docs/index.html

# opção 2: servidor local
env/bin/python -m http.server 8000 --directory docs
# acesse http://localhost:8000
```

### Regenerar dados e assets

Os CSVs consolidados são embutidos em `docs/app.js` (evita problemas de CORS com `file://`). Após atualizar os CSVs:

```bash
env/bin/python scripts/build_presentation_assets.py
```

O script copia as figuras de `outputs/Q1_Flies_Consolidated/`, gera o QR Code (`docs/assets/qr_repo.svg`, requer `segno`), cria uma versão web da foto do microscópio **sem metadados EXIF/GPS** e reescreve o bloco de dados de `docs/app.js`. O Chart.js está incluído localmente em `docs/vendor/`.

### Publicação no GitHub Pages

*Settings → Pages → Build and deployment → Deploy from a branch →* `main` / pasta `/docs`.

---

## 4. Organização do repositório

```
ProjetoFinalRNAP_UnB2026/
├── docs/                      # Apresentação interativa (index.html, styles.css, app.js, assets/, vendor/)
├── outputs/
│   └── Q1_Flies_Consolidated/ # CSVs consolidados (fonte única dos números) e figuras finais
├── papers/                    # Enunciado do projeto e artigos de referência
├── referencias_codigo/        # Código de referência (PCNN / nearest-neighbor-XAI)
├── scripts/                   # Treino de C e S, re-ranking, avaliação e geração da apresentação
├── src/                       # Pacote do projeto (inclui o módulo cbnn de compressão/NCD)
├── tests/                     # Testes
├── data/                      # Micrografias (brutas e segmentadas)
├── run_q1_benchmarks.sh       # Execução dos benchmarks
├── run_q1_flies_noval.sh      # Execução do protocolo Q1 (moscas)
├── requirements.txt / setup.py
└── README.md
```

---

## 5. Referências

1. *Jumbo Token* para *Vision Transformers* eficientes — ICLR 2026.
2. *FG-CCDB / MST* — balanceamento condicional sem rótulos de viés — ICLR 2026.
3. Nguyen et al. *PCNN: Probable-Class Nearest-Neighbor Explanations Improve Fine-Grained Image Classification Accuracy for AIs and Humans* — ICLR 2026.

Os PDFs do enunciado e das referências estão em [`papers/`](papers/).
