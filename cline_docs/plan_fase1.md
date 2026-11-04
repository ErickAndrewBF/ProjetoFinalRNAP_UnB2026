0. Objetivo
Cargar data/processed/{train,val,test} con torchvision.datasets.ImageFolder, aplicar ToTensor() + normalización ImageNet (+ aug ligero en train), extraer frecuencias de clase/grupo y alimentar un WeightedRandomSampler (lógica FG-CCDB).

1. Dependencias (requirements.txt a crear)
torch==2.6.0, torchvision==0.21.0
einops==0.8.0, timm==1.0.12 (necesarios para Módulo 2, pero se listan ya)
numpy, scikit-learn (para clustering de pseudo-grupos en fases posteriores), Pillow, matplotlib (opcional)
Instalación: env/bin/pip install -r requirements.txt (torch no está instalado aún en env/).
2. Extracción de frecuencias desde ImageFolder
ImageFolder expone dataset.targets (lista de ints) y dataset.class_to_idx. A partir de ahí:

class_array = np.array(dataset.targets) (shape N).
class_counts = np.bincount(class_array, minlength=n_classes).
Peso por clase (FG-CCDB clase): class_weights = N / class_counts → sample_weights = class_weights[class_array].
Grupo fino (clase × sesión): parsear sesión del nombre re.search(r'_s(\d+)_', fname); group_array = session * n_classes + class; group_counts = np.bincount(group_array); group_weights = N / group_counts → sample_weights = group_weights[group_array].
Variante condicional fina (group_weight_specific_v4_good):
Matriz G[s][c] = nº muestras con sesión s y clase c.
N_s = Σ_c G[s][c] (total por sesión).
prob = N_s / G ; w[s][c] = prob / G = N_s / G².
sample_weights = w[session][class].
Sobremuestreo: WeightedRandomSampler(sample_weights, num_samples=N, replacement=True) — así las clases/grupos minoritarios (cc, en especial cc_s*) se muestrean más.

3. Estructura de clases a programar en src/dataset.py
Componente	Firma	Responsabilidad
Constantes	IMAGENET_MEAN/STD, IMAGE_SIZE=224	Normalización estándar
Transforms	build_transforms(train: bool) -> transforms.Compose	train: RandomHorizontalFlip + aug ligero (RandomRotation(±10°)/ColorJitter) + ToTensor + Normalize; val/test: solo ToTensor + Normalize (datos ya 224×224, sin resize)
Parseo	parse_session(path: str) -> int	Extrae s{1,2,3} del nombre → dimensión de sesgo
Dataset	class TephritidaeDataset(torchvision.datasets.ImageFolder)	Extiende ImageFolder; computa class_array, session_array, group_array, class_counts, group_counts, n_sessions
Pesos clase	class_weights(ds) -> np.ndarray	N / class_counts[class_array]
Pesos grupo	group_weights(ds) -> np.ndarray	N / group_counts[group_array]
Pesos FG-CCDB	fgccdb_weights(ds) -> np.ndarray	Fórmula G, N_s/G² (condicional fino)
Dispatcher	get_sample_weights(ds, mode: str) -> np.ndarray	`"none"
Sampler	`build_sampler(ds, mode="fgccdb") -> WeightedRandomSampler	None`
Dataloaders	get_dataloaders(root, batch_size, num_workers, sampler_mode="fgccdb") -> dict	Devuelve {"train","val","test"}; train con sampler (shuffle=False), val/test shuffle=False; log de conteos
4. Secuencia de implementación
Crear src/__init__.py y requirements.txt.
src/dataset.py: constantes → build_transforms → parse_session → TephritidaeDataset → extractores de pesos → build_sampler → get_dataloaders.
Smoke-test de validación (ver abajo).
5. Validación (al final, en Act mode)
Verificar conteos: len(train)=680, len(val)=97, len(test)=198 y distribución por clase coincide.
Verificar que class_to_idx == {'af':0,'cc':1} y que el peso del grupo minoritario es mayor.
Iterar el sampler y comprobar que la proporción de clases muestreadas tiende a balancearse (≈50/50 en modo clase; ≈1/6 por grupo en modo grupo/fgccdb).
Verificar batch.shape == (B, 3, 224, 224) y targets.dtype == torch.int64.