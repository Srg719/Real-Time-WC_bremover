"""Generate a crisp multi-size MatteShield.ico app icon using Pillow."""

from pathlib import Path
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)
ICO_PATH = ASSETS / "matteshield.ico"

size = 256
img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
draw = ImageDraw.Draw(img)

# Dark rounded shield background
draw.rounded_rectangle([12, 12, 244, 244], radius=48, fill=(13, 17, 23, 255), outline=(56, 189, 248, 255), width=10)

# Inner emerald shield silhouette + camera lens ring
shield = [(128, 38), (206, 68), (196, 152), (128, 214), (60, 152), (50, 68)]
draw.polygon(shield, fill=(16, 185, 129, 55), outline=(52, 211, 153, 255))
draw.ellipse([80, 74, 176, 170], fill=(15, 23, 42, 255), outline=(56, 189, 248, 255), width=8)
draw.ellipse([104, 98, 152, 146], fill=(56, 189, 248, 255))
draw.ellipse([116, 110, 134, 128], fill=(224, 242, 254, 255))

img.save(ICO_PATH, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
print(f"Generated {ICO_PATH} ({ICO_PATH.stat().st_size} bytes)")
