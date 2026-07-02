from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "static" / "model_architecture_3d.png"


def font(size: int, bold: bool = False):
    paths = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    ]
    for path in paths:
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def darken(color, amount=36):
    return tuple(max(c - amount, 0) if i < 3 else c for i, c in enumerate(color))


def shadow(img, box, radius=24, offset=(0, 16), blur=18, alpha=70):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    x1, y1, x2, y2 = box
    ox, oy = offset
    d.rounded_rectangle((x1 + ox, y1 + oy, x2 + ox, y2 + oy), radius=radius, fill=(18, 38, 30, alpha))
    layer = layer.filter(ImageFilter.GaussianBlur(blur))
    img.alpha_composite(layer)


def gradient_round(img, box, c1, c2, radius=24):
    x1, y1, x2, y2 = map(int, box)
    w, h = x2 - x1, y2 - y1
    grad = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    pix = grad.load()
    for y in range(h):
        for x in range(w):
            t = (x / max(w - 1, 1) * 0.58) + (y / max(h - 1, 1) * 0.42)
            pix[x, y] = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(4))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w, h), radius=radius, fill=255)
    grad.putalpha(mask)
    img.alpha_composite(grad, (x1, y1))


def text_center(draw, box, text, fnt, fill):
    x1, y1, x2, y2 = box
    bbox = draw.textbbox((0, 0), text, font=fnt)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x1 + (x2 - x1 - tw) / 2, y1 + (y2 - y1 - th) / 2 - 2), text, font=fnt, fill=fill)


def cuboid(img, x, y, w, h, depth, color, title, subtitle):
    draw = ImageDraw.Draw(img)
    shadow(img, (x, y + depth, x + w, y + depth + h), radius=26)
    top = [(x + depth, y), (x + w + depth, y), (x + w, y + depth), (x, y + depth)]
    side = [(x + w, y + depth), (x + w + depth, y), (x + w + depth, y + h), (x + w, y + depth + h)]
    draw.polygon(top, fill=tuple(min(c + 38, 255) if i < 3 else c for i, c in enumerate(color)))
    draw.polygon(side, fill=darken(color, 52))
    front_box = (x, y + depth, x + w, y + depth + h)
    gradient_round(img, front_box, color, darken(color, 34), radius=26)
    draw.rounded_rectangle(front_box, radius=26, outline=(255, 255, 255, 90), width=2)
    text_center(draw, (x + 12, y + depth + 26, x + w - 12, y + depth + 62), title, font(23, True), (255, 255, 255, 255))
    text_center(draw, (x + 12, y + depth + 68, x + w - 12, y + depth + 102), subtitle, font(15), (255, 255, 255, 226))
    return {
        "left": x,
        "right": x + w + depth,
        "top": y,
        "bottom": y + depth + h,
        "mid_y": y + depth + h / 2,
        "front_right": x + w,
        "front_left": x,
    }


def arrow(draw, start, end, color=(31, 111, 85, 255), width=6):
    draw.line((start, end), fill=color, width=width)
    ex, ey = end
    sx, sy = start
    if abs(ex - sx) >= abs(ey - sy):
        points = [(ex, ey), (ex - 18, ey - 10), (ex - 18, ey + 10)] if ex >= sx else [(ex, ey), (ex + 18, ey - 10), (ex + 18, ey + 10)]
    else:
        points = [(ex, ey), (ex - 10, ey - 18), (ex + 10, ey - 18)] if ey >= sy else [(ex, ey), (ex - 10, ey + 18), (ex + 10, ey + 18)]
    draw.polygon(points, fill=color)


def routed_arrow(draw, points, color=(31, 111, 85, 255), width=5):
    for start, end in zip(points, points[1:]):
        draw.line((start, end), fill=color, width=width)
    ex, ey = points[-1]
    px, py = points[-2]
    if ey < py:
        head = [(ex, ey), (ex - 10, ey + 18), (ex + 10, ey + 18)]
    elif ey > py:
        head = [(ex, ey), (ex - 10, ey - 18), (ex + 10, ey - 18)]
    elif ex > px:
        head = [(ex, ey), (ex - 18, ey - 10), (ex - 18, ey + 10)]
    else:
        head = [(ex, ey), (ex + 18, ey - 10), (ex + 18, ey + 10)]
    draw.polygon(head, fill=color)


def main():
    img = Image.new("RGBA", (1600, 820), (246, 242, 232, 255))
    draw = ImageDraw.Draw(img)

    bg = Image.new("RGBA", img.size, (0, 0, 0, 0))
    bd = ImageDraw.Draw(bg)
    bd.ellipse((-180, -160, 520, 520), fill=(217, 183, 111, 55))
    bd.ellipse((1160, -120, 1760, 460), fill=(31, 111, 85, 46))
    bd.ellipse((1020, 580, 1680, 1120), fill=(49, 95, 135, 34))
    img.alpha_composite(bg.filter(ImageFilter.GaussianBlur(18)))

    draw.text((64, 52), "LAConformer-ASR模型架构", font=font(42, True), fill=(23, 35, 31, 255))
    draw.text((66, 108), "音频经Log-Mel特征、语言感知前端和Conformer编码器后，由双CTC头输出中文或英文文本", font=font(20), fill=(94, 111, 103, 255))

    y = 245
    d = 34
    nodes = []
    specs = [
        (72, y, 206, 124, d, (214, 169, 72, 255), "音频输入", "16kHz单声道"),
        (342, y, 220, 124, d, (73, 129, 177, 255), "特征提取", "80维Log-Mel"),
        (632, y - 28, 282, 152, 40, (43, 139, 105, 255), "语言感知前端", "CNN + BiLSTM + Attention"),
        (1000, y - 28, 310, 152, 40, (190, 74, 62, 255), "Conformer编码器", "12层共享主干"),
        (1380, y, 150, 124, d, (45, 100, 143, 255), "CTC输出", "zh / en"),
    ]
    for spec in specs:
        nodes.append(cuboid(img, *spec))

    # Main arrows live only in the gaps between nodes.
    for a, b in zip(nodes, nodes[1:]):
        start = (a["right"] + 8, a["mid_y"])
        end = (b["left"] - 16, b["mid_y"])
        arrow(draw, start, end)

    # Language embedding box below the main path.
    shadow(img, (650, 560, 960, 660), radius=24, offset=(0, 12), blur=14, alpha=42)
    gradient_round(img, (650, 560, 960, 660), (255, 253, 246, 255), (236, 245, 240, 255), radius=24)
    draw.rounded_rectangle((650, 560, 960, 660), radius=24, outline=(31, 111, 85, 80), width=2)
    draw.text((690, 590), "语言嵌入注入", font=font(25, True), fill=(31, 111, 85, 255))
    draw.text((690, 626), "注入Conformer第6层", font=font(18), fill=(94, 111, 103, 255))

    # Route injection arrows through open space: LAF bottom -> injection box -> Conformer bottom.
    laf = nodes[2]
    conf = nodes[3]
    routed_arrow(
        draw,
        [
            ((laf["left"] + laf["right"]) / 2, laf["bottom"] + 12),
            ((laf["left"] + laf["right"]) / 2, 530),
            (805, 530),
            (805, 558),
        ],
    )
    routed_arrow(
        draw,
        [
            (960, 610),
            (1110, 610),
            (1110, conf["bottom"] + 30),
            (1165, conf["bottom"] + 30),
            (1165, conf["bottom"] + 10),
        ],
        color=(190, 74, 62, 255),
    )

    # Output note stays away from the main arrows.
    shadow(img, (92, 620, 520, 720), radius=24, offset=(0, 10), blur=14, alpha=38)
    gradient_round(img, (92, 620, 520, 720), (255, 253, 246, 255), (246, 241, 229, 255), radius=24)
    draw.rounded_rectangle((92, 620, 520, 720), radius=24, outline=(217, 183, 111, 96), width=2)
    draw.text((124, 650), "系统输出", font=font(24, True), fill=(23, 35, 31, 255))
    draw.text((124, 684), "识别文本、语言类别、置信度、音频时长与推理耗时", font=font(17), fill=(94, 111, 103, 255))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(OUTPUT, quality=95)
    print(f"written: {OUTPUT}")


if __name__ == "__main__":
    main()
