import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "论文材料" / "figures"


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


def draw_axes(draw, box, title, subtitle):
    x1, y1, x2, y2 = box
    draw.rectangle((0, 0, 1200, 720), fill=(250, 248, 241))
    draw.text((54, 34), title, font=font(30, True), fill=(25, 35, 31))
    draw.text((54, 72), subtitle, font=font(17), fill=(96, 112, 105))
    draw.line((x1, y2, x2, y2), fill=(40, 55, 48), width=2)
    draw.line((x1, y1, x1, y2), fill=(40, 55, 48), width=2)
    for i in range(6):
        y = y2 - (y2 - y1) * i / 5
        draw.line((x1, y, x2, y), fill=(220, 224, 218), width=1)


def text_center(draw, x, y, text, fnt, fill):
    bbox = draw.textbbox((0, 0), text, font=fnt)
    draw.text((x - (bbox[2] - bbox[0]) / 2, y), text, font=fnt, fill=fill)


def line_chart():
    source = ROOT / "speech_recognition_system" / "results" / "train_12k_tuned_reconstructed.csv"
    with source.open(encoding="utf-8") as f:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]

    img = Image.new("RGB", (1200, 720), (250, 248, 241))
    draw = ImageDraw.Draw(img)
    box = (88, 120, 1120, 610)
    draw_axes(draw, box, "图4-1 12k训练损失与验证错误率变化曲线", "左轴：TrainLoss；右轴：错误率/%")
    x1, y1, x2, y2 = box

    def sx(epoch):
        return x1 + (x2 - x1) * (epoch - 1) / 99

    def sy_loss(value):
        return y2 - (y2 - y1) * value / 16

    def sy_err(value):
        return y2 - (y2 - y1) * (value - 40) / 60

    series = [
        ("TrainLoss", "train_loss", sy_loss, (31, 111, 85)),
        ("AvgErr", "avg_err", sy_err, (184, 76, 61)),
        ("ZhCER", "zh_cer", sy_err, (49, 95, 135)),
        ("EnWER", "en_wer", sy_err, (214, 151, 50)),
    ]
    for name, key, sy, color in series:
        points = [(sx(row["epoch"]), sy(row[key])) for row in rows]
        draw.line(points, fill=color, width=4)

    for tick in [1, 20, 40, 60, 80, 100]:
        x = sx(tick)
        draw.line((x, y2, x, y2 + 6), fill=(40, 55, 48), width=2)
        text_center(draw, x, y2 + 14, str(tick), font(14), (80, 88, 84))

    for value in [40, 52, 64, 76, 88, 100]:
        y = sy_err(value)
        draw.text((1130, y - 8), str(value), font=font(13), fill=(96, 112, 105))
    for value in [0, 4, 8, 12, 16]:
        y = sy_loss(value)
        draw.text((42, y - 8), str(value), font=font(13), fill=(96, 112, 105))

    lx, ly = 830, 42
    for index, (name, _key, _sy, color) in enumerate(series):
        draw.rounded_rectangle((lx, ly + index * 30, lx + 24, ly + 16 + index * 30), radius=4, fill=color)
        draw.text((lx + 34, ly - 3 + index * 30), name, font=font(15), fill=(25, 35, 31))
    img.save(FIG_DIR / "fig4_1_training_curves_V2.png", quality=95)


def bar_chart():
    source = ROOT / "speech_recognition_system" / "results" / "ablation_12k_summary.csv"
    with source.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cases = ["full", "no_injection", "no_laf", "inject_3", "inject_9", "inject_11"]
    rows = [next(row for row in rows if row["case"] == case) for case in cases]
    labels = {
        "full": "第6层完整模型",
        "no_injection": "无注入",
        "no_laf": "无LAF",
        "inject_3": "第3层",
        "inject_9": "第9层",
        "inject_11": "第11层",
    }
    colors = [(31, 111, 85), (184, 76, 61), (49, 95, 135), (214, 151, 50), (127, 93, 160), (82, 130, 104)]

    img = Image.new("RGB", (1200, 720), (250, 248, 241))
    draw = ImageDraw.Draw(img)
    box = (90, 120, 1120, 610)
    draw_axes(draw, box, "图4-2 不同结构消融实验结果对比图", "纵轴为最佳AvgErr/%；数值越低表示识别效果越好")
    x1, y1, x2, y2 = box

    for i in range(6):
        y = y2 - (y2 - y1) * i / 5
        draw.text((50, y - 8), str(i * 20), font=font(13), fill=(96, 112, 105))

    gap = 28
    width = (x2 - x1 - gap * (len(rows) + 1)) / len(rows)
    for index, row in enumerate(rows):
        value = float(row["best_avg_err"])
        height = (y2 - y1) * value / 100
        bx = x1 + gap + index * (width + gap)
        by = y2 - height
        draw.rounded_rectangle((bx, by, bx + width, y2), radius=10, fill=colors[index])
        text_center(draw, bx + width / 2, by - 28, f"{value:.2f}", font(15, True), (25, 35, 31))
        text_center(draw, bx + width / 2, y2 + 18, labels[row["case"]], font(14), (25, 35, 31))

    img.save(FIG_DIR / "fig4_2_ablation_comparison_V1.png", quality=95)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    line_chart()
    bar_chart()
    print("written experiment figures")


if __name__ == "__main__":
    main()
