from pathlib import Path
from PIL import Image

bad = []
for p in Path("data/raw/stanford_dogs/Images").rglob("*.jpg"):
    try:
        with Image.open(p) as im:
            im.verify()
    except Exception as e:
        bad.append((p, str(e)))

print(f"Битых файлов: {len(bad)}")
for p, e in bad[:10]:
    print(p, e)
"""
осталось только обучить.
& .\.venv\Scripts\python.exe train.py --mode pretrained_adam 123123213  
"""
