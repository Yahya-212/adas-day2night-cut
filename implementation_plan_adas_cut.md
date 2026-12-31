# Plan d'Implémentation — `adas-day2night-cut`

> **Objectif :** Concevoir un pipeline **Data-Centric Vision Générative** combinant une traduction d'images non appariées **Jour → Nuit (CUT)**, un **filtre qualité 2D par embeddings (Image Mining)** et une **ablation rigoureuse de détection d'objets nocturnes (YOLOv8n)** sur **BDD100K** — croisant directement les 3 modules *Generative AI*, *Image Mining* et *ITS & Smart Car*.

---

## 1. Architecture Globale & Flux de Données

```mermaid
flowchart LR
    A["BDD100K Train<br/>day_train (3000) & night_train (3000)<br/>640×360 (16:9)"] --> B["Brique 1 : CUT GAN<br/>Entraîné sur crops 256×256<br/>Inférence fully-conv 640×360"]
    B --> C["Images traduites<br/>fake_night (640×360)"]
    C --> D["Brique 2 : Filtre 2D (Image Mining)<br/>Axe X : DINOv2 (448×252, 16:9, ÷14)<br/>Axe Y : OpenCLIP zero-shot"]
    D --> E["Scatter Plot 2D +<br/>fake_night_filtered"]
    E --> F["Brique 3 : Ablation YOLOv8n<br/>4 régimes × 2-3 seeds<br/>Même budget de pas de gradient"]
    G["BDD100K Val (GELÉ)<br/>night_test (1000)<br/>ZÉRO data leakage"] --> F
    F --> H["Résultats : mAP@50, mAP@50-95<br/>par classe + FID/LPIPS + ONNX"]
```

---

## 2. Protocole Données & Zéro Data Leakage

### 2.1 Classes ADAS retenues (6 classes majeures)
Pour obtenir des métriques par classe lisibles et statistiquement fiables, les labels BDD100K sont filtrés sur **6 classes ADAS clés** :
`car`, `pedestrian`, `truck`, `bus`, `traffic light`, `traffic sign`.

### 2.2 Découpage strict et hermétique (`src/data/prepare_bdd100k.py`)
Toutes les images sont pré-redimensionnées de `1280×720` vers **`640×360`** *(ratio 16:9 exact, divisible par 8, préservant parfaitement les petits objets et les coordonnées normalisées YOLO)*.

| Split | Source BDD100K | Volume | Utilisation autorisée |
| :--- | :--- | :---: | :--- |
| `day_train` | `train` (`timeofday == daytime`) | 3 000 | Domaine A de **CUT** + entraînement **YOLOv8n** |
| `night_train` | `train` (`timeofday == night`) | 3 000 | Domaine B de **CUT** + calibration des seuils du **filtre 2D** |
| `day_val` | `val` (`timeofday == daytime`) | 500 | Validation / sélection de checkpoint **YOLOv8n** |
| **`night_test`** *(GELÉ)* | `val` (`timeofday == night`) | **1 000** | **Évaluation finale uniquement** (`mAP`, `FID`). Jamais vu par CUT, le filtre 2D ou YOLO train. |

> [!IMPORTANT]
> Un test unitaire bloquant (`tests/test_no_leakage.py`) vérifie que l'intersection des identifiants d'images entre `night_train`, `day_train`, `day_val` et `night_test` est strictement vide (`set() == 0`).

---

## 3. Spécifications des 3 Briques Techniques

### Brique 1 — Traduction Jour → Nuit non appariée : **CUT** (`src/cut/`)

#### Choix architectural : CUT (*Contrastive Unpaired Translation*)
- **Pourquoi CUT et non CycleGAN :** 1 seul générateur + 1 discriminateur + 1 MLP PatchNCE (2× plus léger sur Kaggle T4/P100) ; pas de perte de consistance cyclique rigide qui bride la génération réaliste de phares/lampadaires ; la perte **PatchNCE** aligne explicitement chaque patch spatial entre entrée Jour et sortie Nuit → préservation exacte des boîtes englobantes.
- **Générateur entièrement convolutionnel (`CUTGenerator`) :**
  - Architecture `ResNet-6` ou `ResNet-9` avec `InstanceNorm2d` et **zéro couche linéaire / taille spatiale fixe**.
  - **Entraînement** sur crops aléatoires **`256×256`** extraits dans les images `640×360`.
  - **Inférence** directement à **`640×360`** *(ratio 16:9 intact pour YOLO)*.
  - **Export ONNX** (`opset=17`, axes dynamiques `H, W`) + benchmark latence (ms/frame).

#### Contrainte technique #3 — Extraction vérifiée des couches PatchNCE (`src/cut/networks.py`)
Au lieu d'indices magiques fragiles (`[0, 4, 8, 12, 16]`) sur un `nn.Sequential` plat (qui risquent de capturer une couche `InstanceNorm2d` ou `ReLU` isolée dès qu'on modifie un bloc), l'encodeur du générateur est structuré en **blocs sémantiques nommés** (`nn.ModuleDict` / liste de modules complets) :
- `stem` : `Conv7x7 -> InstanceNorm2d -> ReLU` *(résolution 1×)*
- `down1` : `Conv3x3(stride=2) -> InstanceNorm2d -> ReLU` *(résolution 1/2)*
- `down2` : `Conv3x3(stride=2) -> InstanceNorm2d -> ReLU` *(résolution 1/4)*
- `res_block_0` … `res_block_5` : blocs résiduels complets (`Conv -> IN -> ReLU -> Conv -> IN + skip`)

La méthode `encode_features(x, layer_names=("stem", "down1", "down2", "res_block_1", "res_block_4"))` retourne explicitement les tenseurs en **sortie de blocs complets**.
- **Vérification automatique (`tests/test_nce_layers.py`) :** vérifie dynamiquement que chaque module référencé dans `nce_layers` est bien une instance de `ConvBlock` / `DownBlock` / `ResnetBlock` (et jamais un `nn.InstanceNorm2d`, `nn.ReLU` ou `nn.ReflectionPad2d` isolé), que le nombre de canaux correspond à l'entrée du `PatchSampleF` MLP, et que `CUTGenerator` produit des sorties valides en `256×256` **et** en `640×360`.

#### Métriques génératives (`src/cut/metrics.py`)
- **FID** (*Frechet Inception Distance*) entre `fake_night` et `night_test`.
- **LPIPS** et **SSIM** entre `day_train` et `fake_night`.
- Sauvegarde automatique d'une grille visuelle Jour / Nuit générée à chaque époque pour détecter visuellement tout *mode collapse*.

---

### Brique 2 — Filtre Qualité 2D (*Image Mining* : `src/mining/`)

Pour chaque paire $(x_{\text{day}}, \hat{x}_{\text{night}} = G(x_{\text{day}}))$ en `640×360`, on calcule **2 scores indépendants et visuellement interprétables** :

1. **Axe X — Préservation géométrique ($S_{\text{geom}}$) via `dinov2_vits14` :**
   - **Contrainte technique #2 (Input DINOv2 multiple de 14 en 16:9 exact) :**
     Dans `src/mining/quality_filter.py`, le transform dédié à DINOv2 redimensionne l'image `640×360` vers **`448×252`** :
     - $448 = 32 \times 14$ et $252 = 18 \times 14$ → **strictement divisible par 14** (zéro crash, zéro rognage asymétrique sur la grille de patchs $32 \times 18 = 576$ tokens).
     - Ratio exact : $448 / 252 = 16 / 9$ → **zéro distorsion d'aspect** !
     - Les images originales sur disque restent intactes en `640×360` pour CUT et YOLO.
   - Calcul : similarité cosinus moyenne entre les 576 patch tokens normalisés L2 de $x_{\text{day}}$ et ceux de $\hat{x}_{\text{night}}$ (vérifie qu'aucune voiture/piéton n'a disparu ou fondu).

2. **Axe Y — Réalisme nocturne ($S_{\text{night}}$) via `OpenCLIP ViT-B-32` :**
   - Score zero-shot : différence de similarité cosinus entre les prompts nocturnes (*« a nighttime road driving scene with car headlights and streetlights »*) et diurnes (*« a bright daytime road driving scene under sunlight »*), vérifié contre la distribution de `night_train`.
   - Détecte les traductions ratées (images restées grises ou quasi-diurnes).

3. **Calibration & Visualisation phare (`src/mining/plot_2d_filter.py`) :**
   - Seuils $(\tau_{\text{geom}}, \tau_{\text{night}})$ calibrés à partir des quantiles de `night_train` / `fake_night` (ex. conservation des top ~60–70 % dans le quadrant supérieur droit).
   - Export d'un **scatter plot 2D `(S_geom, S_night)`** annoté des 4 quadrants + grille de vignettes comparant exemples **gardés** vs **rejetés** (artefacts géométriques vs échec nocturne).

---

### Brique 3 — Ablation Détection Nocturne : **YOLOv8n** (`src/detection/`)

#### Les 4 régimes comparatifs (2 à 3 seeds par régime)

| Expérience | Données d'entraînement | Rôle scientifique |
| :---: | :--- | :--- |
| **Exp 1 — Baseline** | `day_train` seul (3 000 img) | Mesure la chute de performance *Day → Night* sans adaptation |
| **Exp 2 — Aug. classique** | `day_train` + transformations photométriques OpenCV/Albumentations (luminosité, gamma, bruit capteur, color jitter) | **Contrôle fort** : prouve si le GAN bat vraiment 3 lignes d'OpenCV |
| **Exp 3 — CUT brut** | `day_train` + toutes les `fake_night` (6 000 img) | Mesure l'effet du GAN **sans** filtrage qualité |
| **Exp 4 — CUT + Filtre 2D** | `day_train` + `fake_night_filtered` (~4 800–5 100 img) | Mesure le gain spécifique de l'approche **Data-Centric (Image Mining)** |

#### Contrainte technique #1 — Budget d'entraînement strictement équitable (`src/detection/train_ablation.py`)
Parce qu'Ultralytics entraîne en **epochs** et que les 4 régimes n'ont pas la même taille $N_k$ (`3 000` vs `6 000` vs `~5 000` images), un nombre fixe d'epochs donnerait **2× plus de pas de gradient** à Exp 3 qu'à Exp 1, ce qui invaliderait la comparaison.

`train_ablation.py` calcule donc automatiquement le nombre d'epochs pour garantir le **même nombre total de pas de gradient** $T_{\text{steps}}$ sur les 4 régimes :
```python
import math

def compute_equal_budget_epochs(num_images: int, batch_size: int, target_steps: int) -> int:
    steps_per_epoch = math.ceil(num_images / batch_size)
    return max(1, round(target_steps / steps_per_epoch))
```
- Exemple avec `batch_size = 16` et `target_steps = 9375` *(équivalent à 50 epochs sur 3 000 images)* :
  - **Exp 1 & Exp 2** ($N = 3000$, `188 steps/epoch`) → **50 epochs** (`9 400 steps`)
  - **Exp 3** ($N = 6000$, `375 steps/epoch`) → **25 epochs** (`9 375 steps`)
  - **Exp 4** ($N = 4800$, `300 steps/epoch`) → **31 epochs** (`9 300 steps`)
- Chaque run enregistre `(num_images, batch_size, epochs, actual_gradient_steps, seed)` dans `results/ablation_manifest.json` pour une transparence totale.

#### Évaluation finale (`src/detection/evaluate_night.py`)
- Évaluation sur **`night_test` (1 000 vraies images de nuit, `imgsz=640`, letterbox 16:9)**.
- Rapport `moyenne ± écart-type` sur les seeds : `mAP@50`, `mAP@50-95`, et breakdown par classe (`car`, `pedestrian`, `traffic light`, `traffic sign`).
- Overlays visuels comparant les détections de Exp 1 vs Exp 2 vs Exp 4 sur les mêmes scènes nocturnes difficiles.

---

## 4. Arborescence du Dépôt GitHub

```text
adas-day2night-cut/
├── configs/
│   └── default.yaml                  # Splits, seeds, target_steps, DINOv2 (448x252), seuils 2D, CUT
├── src/
│   ├── data/
│   │   ├── prepare_bdd100k.py        # Extraction 4 splits (0 leakage) + resize 640x360 + labels YOLO
│   │   └── dataset.py                # Dataset non apparié (crops aléatoires 256x256)
│   ├── cut/
│   │   ├── networks.py               # CUTGenerator (blocs nommés fully-conv) + PatchGAN + PatchSampleF
│   │   ├── losses.py                 # LSGAN + PatchNCE + Identity NCE
│   │   ├── train_cut.py              # Entraînement + grilles visuelles par époque + checkpoints
│   │   ├── infer_cut.py              # Inférence 640x360 (16:9 intact) + export ONNX + latence
│   │   └── metrics.py                # FID, LPIPS, SSIM
│   ├── mining/
│   │   ├── quality_filter.py         # DINOv2 (448x252 exact 16:9, ÷14) + OpenCLIP zero-shot
│   │   └── plot_2d_filter.py         # Scatter plot 2D (S_geom, S_night) + vignettes gardées/rejetées
│   ├── detection/
│   │   ├── classical_night_aug.py    # Augmentation photométrique OpenCV/Albumentations (Exp 2)
│   │   ├── train_ablation.py         # 4 régimes × multi-seed avec compute_equal_budget_epochs()
│   │   └── evaluate_night.py         # Évaluation night_test + tableaux mAP + overlays comparatifs
│   └── app/
│       └── demo.py                   # Mini-démo Gradio/FastAPI : image jour -> CUT 640x360 + YOLO
├── notebooks/
│   └── kaggle_train_pipeline.ipynb   # Notebook reproductible pour GPU Kaggle gratuit (T4/P100)
├── tests/
│   ├── test_no_leakage.py            # 0 chevauchement entre splits
│   ├── test_nce_layers.py            # Vérifie blocs Conv/ResBlock pour PatchNCE + fully-conv 256/640x360
│   ├── test_dinov2_input.py          # Vérifie resize 448x252 (÷14, ratio 16:9) et shape (B, 576, 384)
│   └── test_equal_budget.py          # Vérifie égalité des pas de gradient entre les 4 régimes
├── results/                          # Grilles CUT, scatter plot 2D, ablation_manifest.json, courbes
└── README.md                         # Documentation R&D complète + limites honnêtes
```

---

## 5. Jalons d'Exécution (~6 à 8 jours)

| Jalon | Livrables | Critère de validation |
| :---: | :--- | :--- |
| **J1** | `configs/default.yaml` + `prepare_bdd100k.py` + `test_no_leakage.py` | 4 splits `640×360` propres, boîtes YOLO vérifiées visuellement, tests verts |
| **J2** | `src/cut/` (`networks.py`, `losses.py`, `train_cut.py`) + `test_nce_layers.py` | Blocs PatchNCE vérifiés, overfit sur 10 images OK, inférence `640×360` OK |
| **J3** | Entraînement **CUT** sur Kaggle GPU (40–60 époques sur crops `256×256`) + `infer_cut.py` | Grilles Jour→Nuit propres, `FID` mesuré, export **ONNX** + benchmark latence |
| **J4** | `quality_filter.py` + `test_dinov2_input.py` + `plot_2d_filter.py` | Scatter plot 2D + vignettes gardées/rejetées générés, 0 erreur de patch 14×14 |
| **J5** | `train_ablation.py` + `test_equal_budget.py` + `evaluate_night.py` | 4 régimes × 2–3 seeds à budget de pas égal, tableau `mAP` par classe + analyse d'erreurs |
| **J6** | `demo.py` + `README.md` illustré + push GitHub | Dépôt reproductible prêt à être ajouté aux CV FR & EN |
