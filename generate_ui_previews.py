from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
SHOWCASE_DIR = ROOT / "showcase_assets"
PREVIEW_DIR = ROOT / "previews"

LABELS = [
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Random",
    "Scratch",
    "Near-full",
]

MODEL_META = {
    "hybrid": {"label": "HybridRandomForestOOF", "color": "#FF6B35"},
    "random_forest": {"label": "RandomForest", "color": "#0F8B8D"},
    "extra_trees": {"label": "ExtraTrees", "color": "#2563EB"},
    "small_cnn": {"label": "SmallCNN64OOF", "color": "#C026D3"},
}


def load_json(path: Path) -> dict | list:
    return json.loads(path.read_text(encoding="utf-8"))


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_XL = load_font(40, bold=True)
FONT_LG = load_font(26, bold=True)
FONT_MD = load_font(20, bold=True)
FONT_SM = load_font(16, bold=False)
FONT_SM_BOLD = load_font(16, bold=True)
FONT_XS = load_font(13, bold=False)


def rounded_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: str = "#FFFFFF", outline: str = "#E6ECF3") -> None:
    draw.rounded_rectangle(box, radius=26, fill=fill, outline=outline, width=2)


def render_overlay_image(tensor: np.ndarray, size: int) -> Image.Image:
    valid_mask = tensor[0] > 0
    defect_mask = tensor[1] > 0
    image = np.zeros((tensor.shape[1], tensor.shape[2], 3), dtype=np.uint8)
    image[:] = np.array([248, 250, 252], dtype=np.uint8)
    image[valid_mask] = np.array([195, 216, 242], dtype=np.uint8)
    image[defect_mask] = np.array([255, 107, 53], dtype=np.uint8)
    return Image.fromarray(image).resize((size, size), Image.Resampling.NEAREST)


def paste_card_title(draw: ImageDraw.ImageDraw, x: int, y: int, title: str, body: str) -> None:
    draw.text((x, y), title, font=FONT_LG, fill="#102A43")
    draw.text((x, y + 38), body, font=FONT_SM, fill="#486581")


def draw_metric_card(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], label: str, value: str, note: str, accent: str) -> None:
    rounded_card(draw, box, fill="#FFFFFF")
    x1, y1, _, _ = box
    draw.text((x1 + 24, y1 + 20), label.upper(), font=FONT_XS, fill="#829AB1")
    draw.text((x1 + 24, y1 + 54), value, font=FONT_LG, fill=accent)
    draw.text((x1 + 24, y1 + 92), note, font=FONT_SM, fill="#486581")


def draw_probability_bars(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], probs: np.ndarray, color: str) -> None:
    rounded_card(draw, box)
    x1, y1, x2, _ = box
    draw.text((x1 + 24, y1 + 20), "Probability panel", font=FONT_MD, fill="#102A43")
    top_indices = np.argsort(probs)[::-1][:4]
    for row_index, label_index in enumerate(top_indices):
        y = y1 + 70 + row_index * 55
        label = LABELS[label_index]
        value = float(probs[label_index])
        draw.text((x1 + 24, y), label, font=FONT_SM_BOLD, fill="#102A43")
        draw.rounded_rectangle((x1 + 170, y + 4, x2 - 30, y + 24), radius=10, fill="#EAF0F6")
        bar_width = int((x2 - x1 - 230) * value)
        draw.rounded_rectangle((x1 + 170, y + 4, x1 + 170 + bar_width, y + 24), radius=10, fill=color)
        draw.text((x2 - 82, y), f"{value:.3f}", font=FONT_SM, fill="#486581")


def draw_feature_table(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], rows: list[tuple[str, str]]) -> None:
    rounded_card(draw, box)
    x1, y1, _, _ = box
    draw.text((x1 + 24, y1 + 20), "Feature snapshot", font=FONT_MD, fill="#102A43")
    for idx, (name, value) in enumerate(rows):
        y = y1 + 70 + idx * 38
        draw.text((x1 + 24, y), name, font=FONT_SM, fill="#486581")
        draw.text((x1 + 280, y), value, font=FONT_SM_BOLD, fill="#102A43")


def draw_pipeline_boxes(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int]) -> None:
    rounded_card(draw, box)
    x1, y1, x2, _ = box
    draw.text((x1 + 24, y1 + 20), "Pipeline Studio", font=FONT_MD, fill="#102A43")
    blocks = [
        ("Raw wafer map", "#2563EB"),
        ("4-channel tensor", "#0F8B8D"),
        ("Handcrafted features", "#2563EB"),
        ("CNN probabilities", "#C026D3"),
        ("Hybrid decision", "#FF6B35"),
    ]
    current_x = x1 + 30
    y = y1 + 100
    for index, (label, color) in enumerate(blocks):
        w = 150 if index < 4 else 140
        draw.rounded_rectangle((current_x, y, current_x + w, y + 70), radius=20, fill=color)
        draw.text((current_x + 18, y + 24), label, font=FONT_SM_BOLD, fill="#FFFFFF")
        if index < len(blocks) - 1:
            arrow_x = current_x + w + 12
            draw.line((arrow_x, y + 35, arrow_x + 34, y + 35), fill="#94A3B8", width=4)
            draw.polygon([(arrow_x + 34, y + 35), (arrow_x + 24, y + 28), (arrow_x + 24, y + 42)], fill="#94A3B8")
        current_x += w + 50
    draw.text((x1 + 30, y + 110), "The app can show both the handcrafted feature branch and the CNN branch, then merge them into the hybrid output.", font=FONT_SM, fill="#486581")


def build_overview_preview() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(SHOWCASE_DIR / "app_manifest.csv")
    images = np.load(ARTIFACTS_DIR / "processed" / "images_64.npz")["images"]
    preprocess_summary = load_json(ARTIFACTS_DIR / "processed" / "preprocess_summary.json")
    selection_summary = load_json(REPORTS_DIR / "selection_summary.json")
    presentation_cases = load_json(SHOWCASE_DIR / "presentation_cases.json")
    class_descriptions = load_json(SHOWCASE_DIR / "class_descriptions.json")

    canvas = Image.new("RGB", (1600, 1020), "#F5F8FC")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1600, 1020), fill="#F5F8FC")

    rounded_card(draw, (40, 36, 1030, 250), fill="#FFFFFF")
    draw.text((72, 70), "Wafer Defect Explorer", font=FONT_XL, fill="#102A43")
    draw.text((72, 126), "A polished visual showcase for the leakage-safe 8-class wafer benchmark.", font=FONT_SM_BOLD, fill="#486581")
    draw.text((72, 156), "Users can move from class-level patterns to wafer-level detail, lot behavior, and pipeline interpretation.", font=FONT_SM, fill="#486581")
    badges = ["Lot-based split", "Seed 42", "8 defect classes", "Python-only launch"]
    badge_x = 72
    for badge in badges:
        bbox = draw.textbbox((0, 0), badge, font=FONT_XS)
        width = bbox[2] - bbox[0] + 28
        draw.rounded_rectangle((badge_x, 198, badge_x + width, 228), radius=14, fill="#EAF0F6")
        draw.text((badge_x + 14, 206), badge, font=FONT_XS, fill="#102A43")
        badge_x += width + 12

    draw_metric_card(draw, (1070, 36, 1558, 170), "Benchmark winner", f"{selection_summary['best_model_test_accuracy']:.3f}", "Accuracy on the strict held-out lot split", "#FF6B35")
    draw_metric_card(draw, (1070, 182, 1558, 316), "Macro F1", f"{selection_summary['best_model_test_macro_f1']:.3f}", "Balanced performance across the 8 classes", "#0F8B8D")

    draw_metric_card(draw, (40, 286, 380, 420), "Samples", f"{preprocess_summary['sample_count']:,}", "Filtered to the 8 labeled defect classes", "#2563EB")
    draw_metric_card(draw, (405, 286, 745, 420), "Lots", f"{preprocess_summary['lot_count']:,}", "No lot overlap across train / val / test", "#0F8B8D")
    draw_metric_card(draw, (770, 286, 1110, 420), "Current lens", "Hybrid", "Global model selector is reflected across the app", "#FF6B35")
    draw_metric_card(draw, (1135, 286, 1558, 420), "New page", "Pipeline Studio", "Shows preprocessing, feature creation, and CNN structure", "#C026D3")

    rounded_card(draw, (40, 456, 1558, 970), fill="#FFFFFF")
    paste_card_title(draw, 64, 482, "Featured wafers", "Preview strip generated from actual benchmark samples.")

    hero_samples = presentation_cases["hero_samples"][:4]
    card_x_positions = [64, 435, 806, 1177]
    for sample_id, x in zip(hero_samples, card_x_positions, strict=False):
        index = manifest.index[manifest["sample_id"] == sample_id][0]
        row = manifest.iloc[index]
        card = render_overlay_image(images[index], 260)
        canvas.paste(card, (x, 560))
        draw.text((x, 836), str(row["true_label"]), font=FONT_MD, fill="#102A43")
        draw.text((x, 870), class_descriptions[row["true_label"]], font=FONT_XS, fill="#486581")
        draw.text((x, 902), f"Lot {row['lotName']}  |  Conf. {row['hybrid_confidence']:.3f}", font=FONT_XS, fill="#829AB1")

    canvas.save(PREVIEW_DIR / "overview_preview.png")


def build_spotlight_preview() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(SHOWCASE_DIR / "app_manifest.csv")
    images = np.load(ARTIFACTS_DIR / "processed" / "images_64.npz")["images"]
    features = np.load(ARTIFACTS_DIR / "processed" / "tabular_features.npz")["features"].astype(np.float32)
    feature_names = load_json(ARTIFACTS_DIR / "processed" / "feature_names.json")
    feature_index = {name: idx for idx, name in enumerate(feature_names)}
    probabilities = np.load(SHOWCASE_DIR / "model_probabilities.npz")["hybrid"]
    presentation_cases = load_json(SHOWCASE_DIR / "presentation_cases.json")

    sample_id = presentation_cases["hero_samples"][0]
    index = manifest.index[manifest["sample_id"] == sample_id][0]
    row = manifest.iloc[index]
    vector = features[index]

    canvas = Image.new("RGB", (1600, 1020), "#F5F8FC")
    draw = ImageDraw.Draw(canvas)

    rounded_card(draw, (40, 36, 780, 980), fill="#FFFFFF")
    rounded_card(draw, (820, 36, 1558, 250), fill="#FFFFFF")
    rounded_card(draw, (820, 276, 1558, 610), fill="#FFFFFF")
    rounded_card(draw, (820, 636, 1558, 980), fill="#FFFFFF")

    draw.text((72, 70), "Wafer Spotlight", font=FONT_XL, fill="#102A43")
    draw.text((72, 126), f"Sample {row['sample_id']}  |  True label {row['true_label']}  |  Lot {row['lotName']}", font=FONT_SM_BOLD, fill="#486581")
    canvas.paste(render_overlay_image(images[index], 560), (130, 220))
    draw.text((100, 820), "4-channel wafer tensor preview", font=FONT_MD, fill="#102A43")
    draw.text((100, 854), "Overlay, defect mask, edge distance, and center distance are all derived from the raw wafer map.", font=FONT_SM, fill="#486581")

    draw.text((848, 68), "Selected model lens", font=FONT_MD, fill="#102A43")
    draw.text((848, 110), "HybridRandomForestOOF", font=FONT_LG, fill="#FF6B35")
    draw.text((848, 150), "The selected model prediction and confidence are reflected across this view.", font=FONT_SM, fill="#486581")
    draw.text((848, 192), f"Prediction: {row['hybrid_pred']}    Confidence: {row['hybrid_confidence']:.3f}", font=FONT_SM_BOLD, fill="#102A43")

    draw_probability_bars(draw, (820, 276, 1558, 610), probabilities[index], "#FF6B35")
    feature_rows = [
        ("Defect coverage", f"{vector[feature_index['defect_ratio']]:.3f}"),
        ("Center distance", f"{vector[feature_index['radial_mean']]:.3f}"),
        ("Edge distance", f"{vector[feature_index['edge_distance_mean']]:.3f}"),
        ("Line-like strength", f"{vector[feature_index['largest_component_anisotropy']]:.3f}"),
        ("Skeleton density", f"{vector[feature_index['skeleton_fill_ratio']]:.3f}"),
    ]
    draw_feature_table(draw, (820, 636, 1558, 980), feature_rows)

    canvas.save(PREVIEW_DIR / "spotlight_preview.png")


def build_pipeline_preview() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    canvas = Image.new("RGB", (1600, 960), "#F5F8FC")
    draw = ImageDraw.Draw(canvas)
    rounded_card(draw, (40, 36, 1558, 280), fill="#FFFFFF")
    draw.text((72, 74), "Pipeline Studio", font=FONT_XL, fill="#102A43")
    draw.text((72, 132), "This page explains how data is created before any prediction appears on screen.", font=FONT_SM_BOLD, fill="#486581")
    draw.text((72, 162), "It is designed for users who want to understand the difference between preprocessing, feature engineering, CNN inference, and the final hybrid decision.", font=FONT_SM, fill="#486581")

    draw_pipeline_boxes(draw, (40, 320, 1558, 610))

    rounded_card(draw, (40, 650, 760, 920), fill="#FFFFFF")
    rounded_card(draw, (800, 650, 1558, 920), fill="#FFFFFF")
    draw.text((64, 680), "CNN branch", font=FONT_MD, fill="#102A43")
    stages = [
        ("4 x 64 x 64", "Input tensor"),
        ("16 x 64 x 64", "Conv block 1"),
        ("32 x 32 x 32", "Conv block 2"),
        ("64 x 16 x 16", "Conv block 3"),
        ("128", "Embedding"),
        ("8", "Class scores"),
    ]
    x = 86
    for shape, label in stages:
        draw.rounded_rectangle((x, 760, x + 90, 822), radius=16, fill="#2563EB")
        draw.text((x + 12, 772), shape, font=FONT_XS, fill="#FFFFFF")
        draw.text((x, 836), label, font=FONT_XS, fill="#486581")
        if x < 640:
            draw.line((x + 92, 790, x + 126, 790), fill="#94A3B8", width=4)
        x += 126

    draw.text((824, 680), "Why it matters", font=FONT_MD, fill="#102A43")
    copy = [
        "The tensor branch captures the spatial layout of defects.",
        "The handcrafted feature branch captures geometry and radial structure.",
        "The hybrid model combines both signals and produced the strongest balanced benchmark result.",
        "Users can switch the active model lens and compare how behavior changes across pages.",
    ]
    y = 734
    for line in copy:
        draw.text((824, y), f"- {line}", font=FONT_SM, fill="#486581")
        y += 42

    canvas.save(PREVIEW_DIR / "pipeline_preview.png")


def main() -> int:
    build_overview_preview()
    build_spotlight_preview()
    build_pipeline_preview()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
