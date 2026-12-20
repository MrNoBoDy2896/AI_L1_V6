# AI_L1_V6

Классификация 120 пород собак из Stanford Dogs с помощью EfficientNet-B0.
Проект содержит три сопоставимых эксперимента:

- `pretrained_adam` — веса сверточной части, предобученные на ImageNet, и Adam;
- `pretrained_nadam` — веса сверточной части, предобученные на ImageNet, и NAdam;
- `scratch_adam` — случайная инициализация собственной реализации EfficientNet-B0 и Adam.

## Результаты

Оценка выполнялась на независимой тестовой выборке из 3087 изображений.

| Эксперимент | Accuracy | Precision macro | Recall macro | F1 macro | Precision weighted | Recall weighted | F1 weighted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_adam` | 82.73% | 83.66% | 82.31% | 82.20% | 83.67% | 82.73% | 82.43% |
| `pretrained_nadam` | 82.64% | 83.55% | 82.15% | 82.05% | 83.67% | 82.64% | 82.36% |
| `scratch_adam` | 45.64% | 44.05% | 44.92% | 43.70% | 44.38% | 45.64% | 44.25% |

Лучший результат показал `pretrained_adam`: 2554 изображения из 3087
классифицированы верно. Вариант с NAdam верно классифицировал 2551 изображение.
Разница составляет всего 0.10 п.п. по accuracy.

Обучение предобученных вариантов остановилось на 14-й эпохе после ранней
остановки: минимальный validation loss был получен на 4-й эпохе.
Максимальная validation accuracy для Adam составила 83.80%, для NAdam —
83.67%. Модель со случайной инициализацией прошла все 30 эпох и достигла
максимальной validation accuracy 45.12%.

Основные артефакты находятся в `results/`, графики и матрицы ошибок — в
`plots/`. Конфигурации запусков сохранены в `results/config_<mode>.json`,
истории обучения — в `results/history_<mode>.json`, а итоговые тестовые
метрики — в `results/test_metrics.csv`.

## Архитектура и инициализация

Во всех трёх режимах используется одна реализация EfficientNet-B0 из
`models/efficientnet_custom.py`. Она содержит 16 MBConv-блоков,
Squeeze-and-Excitation, stochastic depth и классификатор на 120 классов.

В предобученных режимах через TorchVision загружаются веса
`EfficientNet_B0_Weights.DEFAULT`, полученные на ImageNet. Совместимые
тензоры сверточной части копируются в нашу реализацию. Классификатор при этом
заменяется новым линейным слоем для 120 пород. В режиме `scratch_adam` веса
собственной модели не загружаются и остаются случайно инициализированными.

Для предобученных вариантов feature extractor использует learning rate
`0.0001`, а классификатор — `0.001`. В варианте с нуля все параметры используют
learning rate `0.001`.

## Подготовка данных

Используется Stanford Dogs Dataset. Перед разбиением изображения с
одинаковым содержимым удаляются по SHA-256 и сохраняется только один экземпляр
каждого файла.

Данные разделяются с фиксацией `seed=42` в пропорции:

- train — 70%;
- validation — 15%;
- test — 15%.

Для train применяются `Resize(256)`, случайное кадрирование `224x224`,
горизонтальное отражение и `ColorJitter`. Для validation и test используются
`Resize(256)` и центральное кадрирование `224x224`. Во всех выборках применяется
нормализация ImageNet.

## Установка

```powershell
python -m pip install -r requirements.txt
python data/prepare_split.py --source path\to\stanford-dogs --output data\split --seed 42
```

## Обучение

```powershell
python train.py --mode pretrained_adam
python train.py --mode pretrained_nadam
python train.py --mode scratch_adam
```

Для всех запусков используются:

- входное изображение `224x224`;
- batch size `32`;
- 30 эпох с ранней остановкой по validation loss;
- patience `10`;
- `CrossEntropyLoss`;
- `CosineAnnealingLR`;
- weight decay `0.0001`;
- seed `42`.

Лучшие checkpoints сохраняются в `checkpoints/<mode>.pth`, истории обучения —
в `results/history_<mode>.json`, а кривые обучения и схема модели — в `plots/`.

## Оценка

```powershell
python evaluate.py --checkpoint checkpoints\pretrained_adam.pth `
  --checkpoint checkpoints\pretrained_nadam.pth `
  --checkpoint checkpoints\scratch_adam.pth
```

Оценка формирует:

- accuracy;
- precision, recall и F1 для macro-усреднения;
- precision, recall и F1 для weighted-усреднения;
- матрицу ошибок;
- примеры верно и неверно классифицированных изображений;
- строки для каждого режима в `results/test_metrics.csv`.
