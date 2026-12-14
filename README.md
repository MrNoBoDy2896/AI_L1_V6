# AI_lab1_v6

Image classification with EfficientNet-B0. The input to the split script must
contain one directory per class, with images inside each class directory.

## Setup and data

```powershell
python -m pip install -r requirements.txt
python data/prepare_split.py --source path\to\images --output data\split --seed 42
```

The split is stratified into 70% training, 15% validation, and 15% test data.
The output directory must not already exist. Images are copied; the source
dataset is left unchanged.

## Training

```powershell
python train.py --mode pretrained_adam
python train.py --mode pretrained_nadam
python train.py --mode scratch_adam
```

Training supports `--epochs`, `--batch-size`, `--learning-rate`, `--patience`,
`--weight-decay`, `--num-workers`, and `--data-dir`. Pretrained modes use
Torchvision's ImageNet-pretrained EfficientNet-B0; the classifier uses the
requested learning rate and the feature extractor uses one tenth of it.
`scratch_adam` uses the explicit implementation in
`models/efficientnet_custom.py`.

The best validation checkpoint is written under `checkpoints/`, training
history under `results/`, and learning curves under `plots/`. The full model
structure is printed in the console and saved as
`plots/<mode>_architecture.txt`; architecture and training-metric diagrams
are saved as `plots/<mode>_architecture.png` and
`plots/<mode>_curves.png`.

## Evaluation

```powershell
python evaluate.py --checkpoint checkpoints\pretrained_adam.pth
```

Evaluation reports accuracy, macro precision/recall/F1, and the confusion
matrix, and writes the metrics to `results/test_metrics.csv`.
