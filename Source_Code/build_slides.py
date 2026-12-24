"""Build clean academic slides for Part 1 (Student A: Phases 1-2).

Creates:
  Presentation/GroupXX_Presentation_Phases1_2.pptx  (editable PowerPoint)
  Presentation/slides_preview.html                  (matching HTML for PDF print)
"""

from __future__ import annotations

import base64
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "Results" / "Figures"
OUT_DIR = ROOT / "Presentation"

# Classic understated academic palette
NAVY = RGBColor(0x1E, 0x3A, 0x52)
TEAL = RGBColor(0x2B, 0x6E, 0x84)
TEXT = RGBColor(0x22, 0x28, 0x31)
MUTED = RGBColor(0x5B, 0x65, 0x70)
BG = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BG = RGBColor(0xF3, 0xF6, 0xF9)
LINE = RGBColor(0xD3, 0xDC, 0xE5)
WARN = RGBColor(0xB8, 0x4A, 0x27)
FONT = "Calibri"


def add_header(slide, title: str, subtitle: str = "", page: int | None = None, total: int = 10) -> None:
    # Subtle top bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.28), Inches(11.6), Inches(0.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    if subtitle:
        sb = slide.shapes.add_textbox(Inches(0.6), Inches(0.76), Inches(11.6), Inches(0.32))
        stf = sb.text_frame
        stf.word_wrap = True
        sp = stf.paragraphs[0]
        sp.text = subtitle
        sp.font.name = FONT
        sp.font.size = Pt(12)
        sp.font.color.rgb = MUTED

    # Thin divider
    div = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.12), Inches(12.13), Inches(0.015))
    div.fill.solid()
    div.fill.fore_color.rgb = LINE
    div.line.fill.background()

    # Footer
    if page is not None:
        ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.08), Inches(9.5), Inches(0.28))
        fp = ft.text_frame.paragraphs[0]
        fp.text = "Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX"
        fp.font.name = FONT
        fp.font.size = Pt(9)
        fp.font.color.rgb = MUTED

        pg = slide.shapes.add_textbox(Inches(11.4), Inches(7.08), Inches(1.33), Inches(0.28))
        pgp = pg.text_frame.paragraphs[0]
        pgp.text = f"{page} / {total}"
        pgp.alignment = PP_ALIGN.RIGHT
        pgp.font.name = FONT
        pgp.font.size = Pt(9)
        pgp.font.color.rgb = MUTED


def add_bullets(slide, items: list[str], left: float, top: float, width: float, height: float,
                size: int = 14, space_after: int = 8) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, text in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18
        if ":" in text and text.startswith("**"):
            end = text.find("**", 2)
            head = text[2:end]
            rest = text[end + 2 :]
            r1 = p.add_run()
            r1.text = "•  " + head
            r1.font.name = FONT
            r1.font.size = Pt(size)
            r1.font.bold = True
            r1.font.color.rgb = NAVY
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT
            r2.font.size = Pt(size)
            r2.font.color.rgb = TEXT
        else:
            r = p.add_run()
            r.text = "•  " + text
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.color.rgb = TEXT


def add_stat_box(slide, value: str, label: str, left: float, top: float, width: float = 2.8, height: float = 1.05,
                 color: RGBColor = NAVY) -> None:
    rect = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    rect.fill.solid()
    rect.fill.fore_color.rgb = CARD_BG
    rect.line.color.rgb = LINE
    rect.line.width = Pt(1)
    rect.adjustments[0] = 0.06

    tb = slide.shapes.add_textbox(Inches(left + 0.16), Inches(top + 0.12), Inches(width - 0.32), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = value
    p1.font.name = FONT
    p1.font.size = Pt(24)
    p1.font.bold = True
    p1.font.color.rgb = color
    p2 = tf.add_paragraph()
    p2.text = label
    p2.font.name = FONT
    p2.font.size = Pt(10.5)
    p2.font.color.rgb = MUTED


def add_picture_fit(slide, path: Path, left: float, top: float, max_w: float, max_h: float) -> None:
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w, h = iw * ratio, ih * ratio
    x = left + (max_w - w) / 2
    y = top + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_pptx() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 10

    # Slide 1: Title
    s = prs.slides.add_slide(blank)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.line.fill.background()

    accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.05), Inches(1.1), Inches(0.08))
    accent.fill.solid()
    accent.fill.fore_color.rgb = RGBColor(0x6C, 0xB4, 0xD0)
    accent.line.fill.background()

    t1 = s.shapes.add_textbox(Inches(0.85), Inches(2.35), Inches(11.4), Inches(1.6))
    tf = t1.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Precision Agriculture Monitoring\nusing Machine Learning"
    p.font.name = FONT
    p.font.size = Pt(40)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    t2 = s.shapes.add_textbox(Inches(0.85), Inches(4.15), Inches(10.5), Inches(0.9))
    tf2 = t2.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "Part 1 — Phases 1 & 2: Data Audit, Cleaning, Spatial & Temporal Analysis"
    p2.font.name = FONT
    p2.font.size = Pt(18)
    p2.font.color.rgb = RGBColor(0xCC, 0xDE, 0xEB)

    t3 = s.shapes.add_textbox(Inches(0.85), Inches(5.65), Inches(10.5), Inches(0.8))
    tf3 = t3.text_frame
    p3 = tf3.paragraphs[0]
    p3.text = "Group XX  |  Student A (Data & Analysis)  |  Master 1 Computer Science  |  December 2026"
    p3.font.name = FONT
    p3.font.size = Pt(13)
    p3.font.color.rgb = RGBColor(0xAA, 0xC1, 0xD3)

    # Slide 2: Dataset & Quality Audit
    s = prs.slides.add_slide(blank)
    add_header(s, "Dataset Overview & Quality Audit", "Phase 1 (Steps 1–4): precision_agriculture_dataset.csv", 2, total)
    add_stat_box(s, "15,000 × 32", "Raw observations × columns", 0.6, 1.45, 2.85)
    add_stat_box(s, "0 / 480,000", "Missing cells (0.00%)", 3.68, 1.45, 2.85)
    add_stat_box(s, "0", "Exact or timestamp duplicates", 6.76, 1.45, 2.85)
    add_stat_box(s, "30 min", "Global sampling step (312.5 d)", 9.84, 1.45, 2.88)

    add_bullets(s, [
        "**Source:** Kaggle Precision Agriculture Monitoring Dataset (colabsss); untouched copy kept in Data/ with SHA-256 hash.",
        "**Target:** environmental_condition (5 classes: Optimal, Dry_Stress, Adverse, High_Humidity, Heat_Stress).",
        "**Permanent key:** row_id (0–14,999) assigned on original row order before any sorting or filtering.",
        "**Physical bounds:** 0 out-of-bounds readings across all 24 numeric variables; no rows dropped.",
        "**Generation artifacts:** Clipped tails on battery_level_pct (1,266 rows at 100%), NPK, soil_moisture, and light_intensity (52 at 100k lux); rainfall is 85.4% zeros.",
        "**Output:** Data/data_clean.csv (15,000 × 26) and Data/data_metadata.csv (15,000 × 8). No imputation, scaling, or selection applied globally.",
    ], 0.6, 2.85, 12.1, 3.8, size=14.5, space_after=11)

    # Slide 3: Target Leakage & Rule Caveat
    s = prs.slides.add_slide(blank)
    add_header(s, "Target Leakage Audit & Labeling Rule", "Phase 1 (Steps 5 & 8): what was removed and what was flagged", 3, total)
    add_picture_fit(s, FIG_DIR / "eda_leakage_proof.png", 0.55, 1.45, 12.2, 3.55)
    add_bullets(s, [
        "**Removed (100% leakage):** irrigation_status (On), irrigation_amount_l (>0), and water_flow_rate_l_min (>0) match Dry_Stress on all 15,000 rows → moved to data_metadata.csv.",
        "**Documented caveat (99.98% rule):** soil_moisture, air_temperature, and relative_humidity reproduce the target on 14,997 / 15,000 rows (3 exact 2-decimal ties). Kept because they are real inputs at prediction time.",
        "**Consequence:** Expect near-1.0 scores from tree models; interpret them with this synthetic labeling rule in mind.",
    ], 0.65, 5.18, 12.0, 1.75, size=13.5, space_after=7)

    # Slide 4: Class Distribution & Outliers
    s = prs.slides.add_slide(blank)
    add_header(s, "Class Imbalance & Categorical Distributions", "Phase 1 (Step 6): descriptive checks only", 4, total)
    add_picture_fit(s, FIG_DIR / "eda_categoricals.png", 0.55, 1.40, 7.6, 5.35)
    add_bullets(s, [
        "**Imbalance ratio:** 10.55 : 1 (Optimal 42.6% vs Heat_Stress 4.0%) — exceeds the 3:1 threshold.",
        "**Metric choice:** Macro-F1 and balanced accuracy are mandatory; accuracy alone hides Heat_Stress / High_Humidity errors.",
        "**Context cols:** crop_type and growth_stage are nearly uniform across 5 levels; sensor_status is 88.0% Active.",
        "**Outliers:** IQR flags 14.6% of rainfall_mm only because Q1 = Q3 = 0. Isolation Forest flags 8.9%; LOF flags 0.01%.",
        "**Decision:** Keep all rows in data_clean.csv; test clipping/weighting inside CV folds only.",
    ], 8.35, 1.65, 4.4, 5.0, size=13.5, space_after=11)

    # Slide 5: Correlations, VIF & PCA
    s = prs.slides.add_slide(blank)
    add_header(s, "Multicollinearity (VIF) & Linear Separability", "Phase 1 (Step 6): two completely separate feature blocks", 5, total)
    add_picture_fit(s, FIG_DIR / "eda_correlation_heatmap.png", 0.45, 1.38, 6.2, 5.45)
    add_picture_fit(s, FIG_DIR / "eda_pca_scatter.png", 6.85, 1.42, 5.95, 3.65)
    add_bullets(s, [
        "**6 pairs > 0.9:** solar ↔ light (0.99), solar ↔ ET (0.97), air_temp ↔ soil_temp (0.96).",
        "**Extreme VIF:** evapotranspiration = 214,030; solar = 88,448; air_temp = 16,378 (almost exact linear formula). Soil/NPK/telemetry VIF ≈ 1.00.",
        "**Separability:** PC1 = 27.9%, PC2 = 6.6%. Global silhouette = −0.045; Adverse/Optimal/Dry overlap heavily in linear space.",
    ], 6.85, 5.20, 5.95, 1.75, size=12.5, space_after=6)

    # Slide 6: Time Axis Regularity
    s = prs.slides.add_slide(blank)
    add_header(s, "Time-Axis Audit: Global vs Per-Sensor", "Phase 2 (Step 1): regular global grid, irregular per node", 6, total)
    add_picture_fit(s, FIG_DIR / "timestamp_checks.png", 0.50, 1.50, 12.3, 4.05)
    add_bullets(s, [
        "**Global grid:** 2024-01-01 00:00 to 2024-11-08 11:30 (312.5 days); 0 missing timestamps; every step is exactly 30 min (48 rows/day).",
        "**24-hour gap rule:** Verified — 24 h equals strictly 48 consecutive rows in global chronological order.",
        "**Per-sensor gaps:** Because sensors are assigned randomly, same-node gaps average 14.97 h (median 10.5 h, max 134 h).",
    ], 0.65, 5.65, 12.0, 1.35, size=13.5, space_after=6)

    # Slide 7: Spatial Decision
    s = prs.slides.add_slide(blank)
    add_header(s, "Spatial Diagnostics — GroupKFold Decision: NO", "Phase 2 (Step 2) & Phase 3 (Step 8): unreliable metadata", 7, total)
    add_picture_fit(s, FIG_DIR / "spatial_diagnostics.png", 0.45, 1.42, 12.4, 4.10)
    add_bullets(s, [
        "**Random sensor–zone mapping:** All 30 sensors appear in all 5 zones (79–116 rows/cell; chi² = 140.48, df = 116, p = 0.0607).",
        "**Unfixed GPS:** 14,957 unique latitudes and 14,929 unique longitudes; every sensor spans ~266 × 195 km (mean IoU = 0.992; zones IoU = 0.999).",
        "**Decision:** Do NOT run spatial GroupKFold or fabricate groups. Recorded as run_spatial_cv: false in spatial_cv_config.json.",
    ], 0.65, 5.62, 12.0, 1.38, size=13.5, space_after=6)

    # Slide 8: Autocorrelation & Stationarity
    s = prs.slides.add_slide(blank)
    add_header(s, "ACF, PACF & Stationarity Diagnostics", "Phase 2 (Step 3): strong 24-hour cycle vs memoryless soil moisture", 8, total)
    add_picture_fit(s, FIG_DIR / "acf_pacf.png", 0.45, 1.35, 8.2, 5.55)
    add_bullets(s, [
        "**Stationarity:** All 8 series reject ADF unit-root (p < 1e-27) and pass KPSS (p ≥ 0.10) — no long-term random-walk drift.",
        "**Diurnal cycle (lag 48):** air_temp (+0.85), relative_humidity (+0.69), soil_temp (+0.79), solar (+0.95), ET (+0.95), leaf_wetness (+0.28).",
        "**i.i.d. series:** soil_moisture (lag-1 −0.005, LB p = 0.40) and rainfall (+0.005, LB p = 0.46) have no temporal memory.",
        "**Target indicators:** Dry_Stress is i.i.d. (p = 0.52); Heat_Stress and High_Humidity cluster diurnally (p ≈ 0).",
    ], 8.85, 1.60, 4.0, 5.1, size=13.0, space_after=11)

    # Slide 9: Seasonality, Drift & Lead-Lag
    s = prs.slides.add_slide(blank)
    add_header(s, "Target Drift & Lead-Lag (±6 h Window)", "Phase 2 (Steps 3–4): flat across months, strong shift by hour", 9, total)
    add_picture_fit(s, FIG_DIR / "target_drift_mesure.png", 0.45, 1.35, 6.2, 2.75)
    add_picture_fit(s, FIG_DIR / "lead_lag_plot.png", 6.75, 1.35, 6.15, 2.95)
    add_picture_fit(s, FIG_DIR / "seasonality_mesure.png", 0.45, 4.20, 6.2, 2.70)
    add_bullets(s, [
        "**Monthly drift:** None. Optimal stays 40–44%, Dry_Stress 22–26%, Heat_Stress 3–5% across Jan–Nov 2024.",
        "**Hourly shift:** Heat_Stress peaks 11–13 h (~20%); High_Humidity peaks 23–02 h (~26%); Optimal peaks dawn/dusk (~70%).",
        "**Lead-lag (±6 h):** Every tested pair peaks at lag 0 — including rainfall → soil_moisture (+0.168; −0.005 at +30 min). Negative lags (red) are forbidden future leakage.",
    ], 6.80, 4.50, 5.95, 2.35, size=12.5, space_after=9)

    # Slide 10: Hand-off to Student B
    s = prs.slides.add_slide(blank)
    add_header(s, "Summary & Hand-off to Phases 3–4", "What Student B receives and key caveats for modeling", 10, total)
    add_stat_box(s, "data_clean.csv", "15,000 × 26 (no leakage)", 0.6, 1.55, 2.85, color=TEAL)
    add_stat_box(s, "Temporal CV: YES", "30-min grid; 24 h = 48 rows", 3.68, 1.55, 2.85, color=TEAL)
    add_stat_box(s, "Spatial CV: NO", "Randomized nodes & GPS", 6.76, 1.55, 2.85, color=WARN)
    add_stat_box(s, "seed = 42", "Pinned in requirements.txt", 9.84, 1.55, 2.88, color=NAVY)

    add_bullets(s, [
        "**Deliverables completed (Student A):** Data audit, data_clean.csv, data_metadata.csv, dataset_manifest.json, EDA/VIF/outlier/separability tables, time-axis & spatial decision docs, ACF/PACF/seasonality/drift/lead-lag tables & plots, README, requirements.txt, Phases 1–2 report & slides.",
        "**For Step 5–7 splits (Student B):** Use chronological dev / 48-row gap / test split, Repeated Stratified K-Fold (3 × 10), and TimeSeriesSplit (5 folds, gap = 48). Skip spatial splits.",
        "**For Step 10 features:** Cyclical hour_sin / hour_cos are justified by the 24 h cycle. Global lags are regular (30 min); per-sensor lags jump across irregular 0.5–134 h gaps.",
        "**For Step 11 modeling & evaluation:** Report Macro-F1 and balanced accuracy (10.55:1 imbalance). Keep scaling/imputation/resampling inside folds and note the synthetic threshold rule & ET collinearity.",
    ], 0.6, 2.98, 12.1, 3.7, size=14.0, space_after=13)

    out_path = OUT_DIR / "GroupXX_Presentation_Phases1_2.pptx"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)
    return out_path


def img_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_html_pdf_source() -> Path:
    """Matching widescreen HTML deck for clean Edge/Chrome PDF export."""
    def fig(name: str) -> str:
        return img_data_uri(FIG_DIR / f"{name}.png")

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Group XX — Phases 1 & 2 Slides</title>
<style>
  @page {{ size: 13.333in 7.5in; margin: 0; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Calibri, "Segoe UI", Arial, sans-serif; color: #222831; background: #fff; }}
  .slide {{
    width: 13.333in; height: 7.5in; position: relative; overflow: hidden;
    page-break-after: always; padding: 0.36in 0.6in 0.48in 0.6in; background: #fff;
  }}
  .slide:last-child {{ page-break-after: auto; }}
  .topbar {{ position: absolute; top: 0; left: 0; right: 0; height: 0.10in; background: #1e3a52; }}
  .title-slide {{ background: #1e3a52; color: #fff; padding: 2.05in 0.85in; }}
  .title-rule {{ width: 1.1in; height: 0.08in; background: #6cb4d0; margin-bottom: 0.28in; }}
  .title-slide h1 {{ font-size: 40pt; line-height: 1.12; margin: 0 0 0.3in 0; }}
  .title-slide h2 {{ font-size: 18pt; font-weight: 400; color: #ccdeeb; margin: 0 0 1.2in 0; }}
  .title-slide p {{ font-size: 13pt; color: #aac1d3; margin: 0; }}
  h1.hdr {{ font-size: 23pt; color: #1e3a52; margin: 0 0 0.05in 0; }}
  .sub {{ font-size: 11.5pt; color: #5b6570; margin: 0 0 0.12in 0; padding-bottom: 0.10in; border-bottom: 1.5px solid #d3dce5; }}
  .stats {{ display: flex; gap: 0.22in; margin: 0.22in 0 0.26in 0; }}
  .card {{ flex: 1; background: #f3f6f9; border: 1px solid #d3dce5; border-radius: 7px; padding: 0.16in 0.2in; }}
  .card .val {{ font-size: 22pt; font-weight: 700; color: #1e3a52; }}
  .card.teal .val {{ color: #2b6e84; }}
  .card.warn .val {{ color: #b84a27; }}
  .card .lbl {{ font-size: 10pt; color: #5b6570; margin-top: 0.04in; }}
  ul {{ margin: 0.10in 0 0 0; padding-left: 0.24in; }}
  li {{ font-size: 13.5pt; line-height: 1.32; margin-bottom: 0.12in; }}
  li b {{ color: #1e3a52; }}
  .row {{ display: flex; gap: 0.26in; align-items: flex-start; margin-top: 0.12in; }}
  .col {{ flex: 1; }}
  img {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}
  .footer {{ position: absolute; bottom: 0.18in; left: 0.6in; right: 0.6in; display: flex; justify-content: space-between; font-size: 9pt; color: #5b6570; }}
  .compact li {{ font-size: 12pt; margin-bottom: 0.08in; line-height: 1.26; }}
</style></head><body>

<section class="slide title-slide">
  <div class="title-rule"></div>
  <h1>Precision Agriculture Monitoring<br>using Machine Learning</h1>
  <h2>Part 1 — Phases 1 &amp; 2: Data Audit, Cleaning, Spatial &amp; Temporal Analysis</h2>
  <p>Group XX &nbsp;|&nbsp; Student A (Data &amp; Analysis) &nbsp;|&nbsp; Master 1 Computer Science &nbsp;|&nbsp; December 2026</p>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Dataset Overview &amp; Quality Audit</h1>
  <div class="sub">Phase 1 (Steps 1–4): precision_agriculture_dataset.csv</div>
  <div class="stats">
    <div class="card"><div class="val">15,000 × 32</div><div class="lbl">Raw observations × columns</div></div>
    <div class="card"><div class="val">0 / 480,000</div><div class="lbl">Missing cells (0.00%)</div></div>
    <div class="card"><div class="val">0</div><div class="lbl">Exact or timestamp duplicates</div></div>
    <div class="card"><div class="val">30 min</div><div class="lbl">Global sampling step (312.5 d)</div></div>
  </div>
  <ul>
    <li><b>Source:</b> Kaggle Precision Agriculture Monitoring Dataset (colabsss); untouched copy kept in <code>Data/</code> with SHA-256 hash.</li>
    <li><b>Target:</b> <code>environmental_condition</code> (5 classes: Optimal, Dry_Stress, Adverse, High_Humidity, Heat_Stress).</li>
    <li><b>Permanent key:</b> <code>row_id</code> (0–14,999) assigned on original row order before any sorting or filtering.</li>
    <li><b>Physical bounds:</b> 0 out-of-bounds readings across all 24 numeric variables; no rows dropped.</li>
    <li><b>Generation artifacts:</b> Clipped tails on battery (1,266 rows at 100%), NPK, soil moisture, and light (52 at 100k lux); rainfall is 85.4% zeros.</li>
    <li><b>Output:</b> <code>Data/data_clean.csv</code> (15,000 × 26) and <code>Data/data_metadata.csv</code> (15,000 × 8). No imputation, scaling, or selection applied globally.</li>
  </ul>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>2 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Target Leakage Audit &amp; Labeling Rule</h1>
  <div class="sub">Phase 1 (Steps 5 &amp; 8): what was removed and what was flagged</div>
  <img src="{fig('eda_leakage_proof')}" style="max-height:3.65in; margin:0.15in auto 0.2in auto;">
  <ul class="compact">
    <li><b>Removed (100% leakage):</b> <code>irrigation_status</code> (On), <code>irrigation_amount_l</code> (&gt;0), and <code>water_flow_rate_l_min</code> (&gt;0) match <code>Dry_Stress</code> on all 15,000 rows → moved to <code>data_metadata.csv</code>.</li>
    <li><b>Documented caveat (99.98% rule):</b> <code>soil_moisture_pct</code>, <code>air_temperature_c</code>, and <code>relative_humidity_pct</code> reproduce the target on 14,997 / 15,000 rows (3 exact 2-decimal ties). Kept because they are primary inputs available at prediction time.</li>
    <li><b>Consequence:</b> Expect near-1.0 scores from tree models; interpret them with this synthetic labeling rule in mind.</li>
  </ul>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>3 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Class Imbalance &amp; Categorical Distributions</h1>
  <div class="sub">Phase 1 (Step 6): descriptive checks only</div>
  <div class="row">
    <div style="flex:1.65;"><img src="{fig('eda_categoricals')}" style="max-height:5.15in;"></div>
    <div class="col" style="padding-top:0.25in;">
      <ul class="compact">
        <li><b>Imbalance ratio:</b> 10.55 : 1 (Optimal 42.6% vs Heat_Stress 4.0%) — exceeds the 3:1 threshold.</li>
        <li><b>Metric choice:</b> Macro-F1 and balanced accuracy are mandatory; accuracy alone hides Heat_Stress and High_Humidity errors.</li>
        <li><b>Context cols:</b> <code>crop_type</code> and <code>growth_stage</code> are nearly uniform across 5 levels; <code>sensor_status</code> is 88.0% Active.</li>
        <li><b>Outliers:</b> IQR flags 14.6% of <code>rainfall_mm</code> only because Q1 = Q3 = 0. Isolation Forest flags 8.9%; LOF flags 0.01%.</li>
        <li><b>Decision:</b> Keep all rows in <code>data_clean.csv</code>; test clipping/weighting inside CV folds only.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>4 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Multicollinearity (VIF) &amp; Linear Separability</h1>
  <div class="sub">Phase 1 (Step 6): two completely separate feature blocks</div>
  <div class="row">
    <div style="flex:1.05;"><img src="{fig('eda_correlation_heatmap')}" style="max-height:5.3in;"></div>
    <div style="flex:1;">
      <img src="{fig('eda_pca_scatter')}" style="max-height:3.6in; margin-bottom:0.16in;">
      <ul class="compact">
        <li><b>6 pairs &gt; 0.9:</b> solar ↔ light (0.99), solar ↔ ET (0.97), air_temp ↔ soil_temp (0.96).</li>
        <li><b>Extreme VIF:</b> evapotranspiration = 214,030; solar = 88,448; air_temp = 16,378. Soil/NPK/telemetry VIF ≈ 1.00.</li>
        <li><b>Separability:</b> PC1 = 27.9%, PC2 = 6.6%. Global silhouette = −0.045; Adverse/Optimal/Dry overlap heavily in linear space.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>5 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Time-Axis Audit: Global vs Per-Sensor</h1>
  <div class="sub">Phase 2 (Step 1): regular global grid, irregular per node</div>
  <img src="{fig('timestamp_checks')}" style="max-height:4.0in; margin:0.15in auto 0.25in auto;">
  <ul>
    <li><b>Global grid:</b> 2024-01-01 00:00 to 2024-11-08 11:30 (312.5 days); 0 missing timestamps; every step is exactly 30 min (48 rows/day).</li>
    <li><b>24-hour gap rule:</b> Verified — 24 h equals strictly 48 consecutive rows in global chronological order.</li>
    <li><b>Per-sensor gaps:</b> Because sensors are assigned randomly, same-node gaps average <b>14.97 h</b> (median 10.5 h, max 134 h).</li>
  </ul>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>6 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Spatial Diagnostics — GroupKFold Decision: NO</h1>
  <div class="sub">Phase 2 (Step 2) &amp; Phase 3 (Step 8): unreliable spatial metadata</div>
  <img src="{fig('spatial_diagnostics')}" style="max-height:4.0in; margin:0.12in auto 0.22in auto;">
  <ul>
    <li><b>Random sensor–zone mapping:</b> All 30 sensors appear in all 5 zones (79–116 rows/cell; χ² = 140.48, df = 116, p = 0.0607).</li>
    <li><b>Unfixed GPS:</b> 14,957 unique latitudes and 14,929 unique longitudes; every sensor spans ~266 × 195 km (mean IoU = 0.992; zones IoU = 0.999).</li>
    <li><b>Decision:</b> Do <b>not</b> run spatial GroupKFold or fabricate groups. Recorded as <code>run_spatial_cv: false</code> in <code>spatial_cv_config.json</code>.</li>
  </ul>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>7 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">ACF, PACF &amp; Stationarity Diagnostics</h1>
  <div class="sub">Phase 2 (Step 3): strong 24-hour cycle vs memoryless soil moisture</div>
  <div class="row">
    <div style="flex:1.95;"><img src="{fig('acf_pacf')}" style="max-height:5.3in;"></div>
    <div class="col" style="padding-top:0.2in;">
      <ul class="compact">
        <li><b>Stationarity:</b> All 8 series reject ADF unit-root (p &lt; 10⁻²⁷) and pass KPSS (p ≥ 0.10) — no long-term random-walk drift.</li>
        <li><b>Diurnal cycle (lag 48):</b> air_temp (+0.85), relative_humidity (+0.69), soil_temp (+0.79), solar (+0.95), ET (+0.95), leaf_wetness (+0.28).</li>
        <li><b>i.i.d. series:</b> soil_moisture (lag-1 −0.005, LB p = 0.40) and rainfall (+0.005, LB p = 0.46) have no temporal memory.</li>
        <li><b>Target indicators:</b> Dry_Stress is i.i.d. (p = 0.52); Heat_Stress and High_Humidity cluster diurnally (p ≈ 0).</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>8 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Target Drift &amp; Lead-Lag (±6 h Window)</h1>
  <div class="sub">Phase 2 (Steps 3–4): flat across months, strong shift by hour</div>
  <div class="row">
    <div class="col">
      <img src="{fig('target_drift_mesure')}" style="max-height:2.55in; margin-bottom:0.14in;">
      <img src="{fig('seasonality_mesure')}" style="max-height:2.55in;">
    </div>
    <div class="col">
      <img src="{fig('lead_lag_plot')}" style="max-height:2.85in; margin-bottom:0.18in;">
      <ul class="compact">
        <li><b>Monthly drift:</b> None. Optimal stays 40–44%, Dry_Stress 22–26%, Heat_Stress 3–5% across Jan–Nov 2024.</li>
        <li><b>Hourly shift:</b> Heat_Stress peaks 11–13 h (~20%); High_Humidity peaks 23–02 h (~26%); Optimal peaks dawn/dusk (~70%).</li>
        <li><b>Lead-lag (±6 h):</b> Every tested pair peaks at lag 0 — including rainfall → soil_moisture (+0.168; −0.005 at +30 min). Red zone = forbidden future lags.</li>
      </ul>
    </div>
  </div>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>9 / 10</span></div>
</section>

<section class="slide">
  <div class="topbar"></div>
  <h1 class="hdr">Summary &amp; Hand-off to Phases 3–4</h1>
  <div class="sub">What Student B receives and key caveats for modeling</div>
  <div class="stats">
    <div class="card teal"><div class="val">data_clean.csv</div><div class="lbl">15,000 × 26 (no leakage)</div></div>
    <div class="card teal"><div class="val">Temporal CV: YES</div><div class="lbl">30-min grid; 24 h = 48 rows</div></div>
    <div class="card warn"><div class="val">Spatial CV: NO</div><div class="lbl">Randomized nodes &amp; GPS</div></div>
    <div class="card"><div class="val">seed = 42</div><div class="lbl">Pinned in requirements.txt</div></div>
  </div>
  <ul>
    <li><b>Completed (Student A):</b> Data audit, <code>data_clean.csv</code>, <code>data_metadata.csv</code>, manifest, EDA/VIF/outlier/separability tables, time-axis &amp; spatial decision docs, ACF/PACF/seasonality/drift/lead-lag outputs, README, requirements.txt, Phases 1–2 report &amp; slides.</li>
    <li><b>For Steps 5–7 splits (Student B):</b> Chronological dev / 48-row gap / test split, Repeated Stratified K-Fold (3 × 10), and TimeSeriesSplit (5 folds, gap = 48). Skip spatial splits.</li>
    <li><b>For Step 10 features:</b> Cyclical <code>hour_sin</code> / <code>hour_cos</code> are justified by the 24 h cycle. Global lags are regular (30 min); per-sensor lags jump across irregular 0.5–134 h gaps.</li>
    <li><b>For Step 11 evaluation:</b> Prioritize Macro-F1 and balanced accuracy (10.55:1 imbalance). Keep learned preprocessing inside folds; document the synthetic target rule and ET collinearity.</li>
  </ul>
  <div class="footer"><span>Precision Agriculture Monitoring — Part 1 (Phases 1–2) | Group XX</span><span>10 / 10</span></div>
</section>

</body></html>
"""
    html_path = OUT_DIR / "_slides_export.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


if __name__ == "__main__":
    p = build_pptx()
    h = build_html_pdf_source()
    print(f"Saved PPTX: {p}")
    print(f"Saved HTML: {h}")
