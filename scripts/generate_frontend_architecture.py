from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUT = BASE_DIR / "static" / "model_architecture_3d.png"

W, H = 1600, 720
img = Image.new("RGB", (W, H), "#fbf7ed")
d = ImageDraw.Draw(img)

FONT_TIMES = r"C:\Windows\Fonts\times.ttf"
FONT_TIMES_BOLD = r"C:\Windows\Fonts\timesbd.ttf"
FONT_CN = r"C:\Windows\Fonts\msyh.ttc"
FONT_CN_BOLD = r"C:\Windows\Fonts\simhei.ttf"


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


F_TITLE = font(FONT_TIMES_BOLD, 46)
F_SUB = font(FONT_CN, 25)
F_BOX_EN = font(FONT_TIMES_BOLD, 29)
F_BOX_EN_SMALL = font(FONT_TIMES, 23)
F_BOX_CN = font(FONT_CN_BOLD, 27)
F_BOX_CN_SMALL = font(FONT_CN, 22)
F_NOTE = font(FONT_CN, 24)
F_NOTE_BOLD = font(FONT_CN_BOLD, 26)

INK = "#101816"
MUTED = "#26342f"
GREEN = "#185d47"
RED = "#b23f34"
BLUE = "#446f98"
CREAM = "#fffdf6"


def center_text(box: tuple[int, int, int, int], text: str, text_font, fill: str) -> None:
    x1, y1, x2, y2 = box
    bbox = d.textbbox((0, 0), text, font=text_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text((x1 + (x2 - x1 - tw) / 2, y1 + (y2 - y1 - th) / 2), text, font=text_font, fill=fill)


def draw_block(
    x: int,
    y: int,
    w: int,
    h: int,
    title_en: str,
    title_cn: str,
    sub: str,
    fill: str,
    border: str,
    red_border: bool = False,
) -> tuple[int, int, int, int]:
    ox, oy = 14, -12
    d.rounded_rectangle([x + 8, y + 12, x + w + 8, y + h + 12], radius=24, fill="#d9d0b8")
    d.polygon([(x + 20, y + oy), (x + w, y + oy), (x + w + ox, y), (x + 34, y)], fill="#eee5cf")
    d.polygon([(x + w, y + oy), (x + w + ox, y), (x + w + ox, y + h - 4), (x + w, y + h)], fill="#d9cda9")
    border_color = RED if red_border else border
    border_width = 5 if red_border else 3
    d.rounded_rectangle([x, y, x + w, y + h], radius=24, fill=fill, outline=border_color, width=border_width)
    d.text((x + 22, y + 26), title_en, font=F_BOX_EN, fill=INK)
    d.text((x + 22, y + 68), title_cn, font=F_BOX_CN, fill=INK)
    d.text((x + 22, y + h - 42), sub, font=F_BOX_CN_SMALL, fill=MUTED)
    return (x, y, x + w, y + h)


def draw_arrow(x1: int, y1: int, x2: int, y2: int, color: str = GREEN, width: int = 8) -> None:
    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    length = 24
    spread = 0.48
    base = (x2 - length * math.cos(angle), y2 - length * math.sin(angle))
    d.line([x1, y1, base[0], base[1]], fill=color, width=width)
    p1 = (x2 - length * math.cos(angle - spread), y2 - length * math.sin(angle - spread))
    p2 = (x2 - length * math.cos(angle + spread), y2 - length * math.sin(angle + spread))
    d.polygon([p1, (x2, y2), p2], fill=color)


d.rectangle([0, 0, W, H], fill="#fbf7ed")
d.ellipse([-120, 520, 340, 940], fill="#f0dfb7")
d.ellipse([1240, -170, 1770, 330], fill="#dcece4")
d.rounded_rectangle([30, 30, W - 30, H - 30], radius=34, fill="#fffaf0", outline="#d9cba7", width=2)

d.text((70, 58), "LAConformer-ASR", font=F_TITLE, fill=INK)
d.text((70, 112), "语言感知Conformer模型：直线数据流 + 第6层语言嵌入注入", font=F_SUB, fill=MUTED)

y = 220
b1 = draw_block(70, y, 205, 150, "Audio Input", "音频输入", "16 kHz Mono", "#f6df9e", "#b8892d")
b2 = draw_block(330, y, 230, 150, "Log-Mel", "声学特征", "80-D Features", "#d9e9f7", BLUE)
b3 = draw_block(620, y, 335, 170, "LAF Frontend", "语言感知前端", "CNN + BiLSTM + Attention", "#dcf0e7", GREEN)
b4 = draw_block(1030, y, 310, 170, "Conformer", "共享编码器×12", "Layer 6 Injection", "#fff4ef", RED, True)
b5 = draw_block(1408, y, 132, 170, "CTC", "双输出头", "ZH / EN", "#f4e6cf", "#9f6a1e")

draw_arrow(b1[2] + 24, y + 75, b2[0] - 24, y + 75)
draw_arrow(b2[2] + 24, y + 75, b3[0] - 24, y + 75)
draw_arrow(b3[2] + 24, y + 85, b4[0] - 24, y + 85)
draw_arrow(b4[2] + 24, y + 85, b5[0] - 24, y + 85)

inj = (805, 485, 1195, 565)
d.rounded_rectangle([inj[0] + 8, inj[1] + 10, inj[2] + 8, inj[3] + 10], radius=24, fill="#d8d0bd")
d.rounded_rectangle(inj, radius=24, fill=CREAM, outline=GREEN, width=4)
center_text((inj[0], inj[1] + 8, inj[2], inj[1] + 40), "Language Embedding Injection", F_BOX_EN_SMALL, INK)
center_text((inj[0], inj[1] + 42, inj[2], inj[3] - 6), "语言嵌入注入第6层", F_NOTE_BOLD, INK)
draw_arrow(778, b3[3] + 26, 885, inj[1] - 16, color=GREEN, width=7)
draw_arrow(1110, inj[1] - 16, 1160, b4[3] + 6, color=GREEN, width=7)

outbox = (1330, 500, 1540, 590)
d.rounded_rectangle([outbox[0] + 8, outbox[1] + 10, outbox[2] + 8, outbox[3] + 10], radius=24, fill="#d8d0bd")
d.rounded_rectangle(outbox, radius=24, fill=CREAM, outline="#9f382d", width=4)
center_text((outbox[0], outbox[1] + 10, outbox[2], outbox[1] + 44), "Text Output", F_BOX_EN_SMALL, INK)
center_text((outbox[0], outbox[1] + 45, outbox[2], outbox[3] - 4), "识别文本", F_NOTE_BOLD, INK)
draw_arrow(1465, b5[3] + 18, 1465, outbox[1] - 18, color=RED, width=7)

d.rounded_rectangle([70, 620, 1538, 664], radius=18, fill="#f7f0df", outline="#e4d2a6", width=2)
d.text(
    (96, 630),
    "主流程采用直线箭头表示声学信息流；下方分支表示语言嵌入在Conformer第6层完成条件注入。",
    font=F_NOTE,
    fill=INK,
)

img.save(OUTPUT, quality=95)
print(OUTPUT)
