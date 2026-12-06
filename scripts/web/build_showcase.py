#!/usr/bin/env python3
"""Single-source generator for the PrimateFace project showcase page.

Generates a clean, self-contained HTML page from ONE source of truth for:
  1. Local preview (--target preview)
  2. KordingLab/PrimateFace GitHub Pages (--target kordinglab -> site/index.html)
  3. pipeparodi.com/primateface/ Jekyll subpage (--target pipeparodi -> primateface/index.html)

All quantitative figures match PrimateFace v1.0.0.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import pathlib
from typing import Dict, List

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
HF_DEMO_BASE = "https://huggingface.co/fparodi/primateface-models/resolve/main/v1.0.0/demos"

LANDMARK_CSV_CANDIDATES = [
    REPO_ROOT / "docs/assets/ed_table2_unified_104.csv",
]

DEMOS = [
    {
        "id": "detection",
        "num": "01",
        "short": "Face Detection",
        "subtitle": "RF-DETR-M · 69 genera",
        "title": "Cross-species face detection and genus sorting",
        "file": "demo1_face_detection.mp4",
        "thumb": "demo1_face_detection.jpg",
        "muted_default": True,
        "has_audio": False,
        "summary": (
            "Ear-excluded face detection across apes, Old World monkeys, New World monkeys, and "
            "strepsirrhines (0/600 false positives on non-primate wildlife at cutoff 0.70), paired "
            "with calibrated ConvNeXt-Small genus probabilities."
        ),
        "code": (
            "import primateface\n\n"
            "pf = primateface.PrimateFace()\n"
            "faces = pf.analyze(\"clip.mp4\", det_threshold=0.70)\n"
            "# -> ear-excluded boxes, confidence scores & 69-genus probabilities"
        ),
        "credit": "CC-BY 4.0 clips · GorillaFACS, BonoboFACS, JapaneseMaqFACS, CalliFACS",
    },
    {
        "id": "landmarks68",
        "num": "02",
        "short": "68-Pt Landmarks",
        "subtitle": "ViTPose-L · COCO-68",
        "title": "68 anatomical landmarks across clades",
        "file": "demo2_landmarks_68pt.mp4",
        "thumb": "demo2_landmarks_68pt.jpg",
        "muted_default": True,
        "has_audio": False,
        "summary": (
            "ViTPose-L tracks 68 landmarks along the jaw, eyebrows, nose, eyes, and outer and inner "
            "lips (~1.2 px median error on a 200 px face). Identical weights are available via "
            "MMPose, DeepLabCut 3, Lightning Pose 2, and SLEAP-NN."
        ),
        "code": (
            "pf = primateface.PrimateFace(pose_model=\"vitpose_l\")\n"
            "face = pf.analyze(\"gorilla.jpg\")[0]\n"
            "print(face.landmarks.shape)  # (68, 3): x, y, confidence"
        ),
        "credit": "CC-BY 4.0 clips · GorillaFACS, BonoboFACS, JapaneseMaqFACS, CalliFACS",
    },
    {
        "id": "conversion",
        "num": "03",
        "short": "68 ↔ 48 Bridge",
        "subtitle": "Pure NumPy · CPU",
        "title": "Bidirectional 68 ↔ 48 landmark conversion",
        "file": "demo3_conversion_68_to_48.mp4",
        "thumb": "demo3_conversion_68_to_48.jpg",
        "muted_default": True,
        "has_audio": False,
        "summary": (
            "Translate between COCO-68 (0–67) and the 48-point human–macaque bridge schema (29 shared "
            "circles + 19 DeepLabCut-55 triangles) using a lightweight pure-NumPy Procrustes RBF "
            "converter running in 1.27 ms per face on CPU."
        ),
        "code": (
            "from procrustes_krr_converter import ProcrustesRBFConverter\n\n"
            "conv = ProcrustesRBFConverter.load(\"primateface_68to48_procrustes_krr_v1.0.0.npz\")\n"
            "xy48 = conv.predict(xy68)           # 68 -> 48 on CPU\n"
            "xy68_hat = conv.predict_reverse(xy48)"
        ),
        "credit": "CC-BY 4.0 clips · JapaneseMaqFACS S23 & GorillaFACS S27",
    },
    {
        "id": "howler",
        "num": "04",
        "short": "Wild Howler Audio",
        "subtitle": "Zero retraining · Audio",
        "title": "Wild Alouatta vocal–motor kinematics",
        "file": "demo4_howler_vocal_motor.mp4",
        "thumb": "demo4_howler_vocal_motor.jpg",
        "muted_default": False,
        "has_audio": True,
        "summary": (
            "Zero-retraining tracking across 59 wild howler monkey clips (57 independent uploaders, "
            "150 howl bouts). Inner-lip mouth opening normalized by interocular distance tracks "
            "acoustic amplitude above circular-shift nulls (median Δr = +0.264, P = 1.33 × 10⁻⁶)."
        ),
        "code": (
            "from primateface.analysis.kinematics import mouth_aperture, interocular_distance\n\n"
            "iod = interocular_distance(face.landmarks)\n"
            "norm_mouth = mouth_aperture(face.landmarks) / iod"
        ),
        "credit": "Supplementary Video 1 · 4 wild Alouatta field recordings (31.1 s, sound on)",
    },
    {
        "id": "kinematics",
        "num": "05",
        "short": "Genus & Kinematics",
        "subtitle": "69 genera · 3D pose",
        "title": "Genus classification, head pose, and live kinematics",
        "file": "demo5_genus_and_kinematics.mp4",
        "thumb": "demo5_genus_and_kinematics.jpg",
        "muted_default": True,
        "has_audio": False,
        "summary": (
            "Calibrated ConvNeXt-Small sorts faces across 69 primate genera (96.0% top-1, 98.8% "
            "top-5, ECE = 0.014), while built-in geometry helpers compute IOD-normalized mouth, eye, "
            "and brow kinematics alongside 3D yaw, pitch, and roll every frame."
        ),
        "code": (
            "from classify_genus import PrimateGenusClassifier\n\n"
            "clf = PrimateGenusClassifier(\"primateface_genus_convnext_s_v1.0.0.pth\")\n"
            "pred = clf.predict(crop)  # {'genus': 'Gorilla', 'confidence': 0.982}\n"
            "yaw, pitch, roll = face.head_pose"
        ),
        "credit": "CC-BY 4.0 clips · GorillaFACS, JapaneseMaqFACS, CalliFACS",
    },
    {
        "id": "alignment",
        "num": "06",
        "short": "Alignment & Gaps",
        "subtitle": "Eye alignment · Video",
        "title": "68-point eye alignment and explicit video gap handling",
        "file": "demo6_alignment_and_continuity.mp4",
        "thumb": "demo6_alignment_and_continuity.jpg",
        "muted_default": True,
        "has_audio": False,
        "summary": (
            "Two-point Umeyama eye alignment stabilizes faces across poses, improving ArcFace individual "
            "recognition by +10.0 to +13.2 pp across C-Zoo, Witham, and C-Tai. In video, missed "
            "frames stay blank rather than interpolating across occlusions."
        ),
        "code": (
            "# Frame-by-frame video export: missed frames stay blank (no gap hallucination)\n"
            "primateface video cayo_clip.mp4 --det-threshold 0.70 --out results.csv"
        ),
        "credit": "CC-BY 4.0 FACS clips + Cayo Santiago 3,765-frame continuity audit",
    },
]

QUICKSTART_STEPS = [
    {
        "id": "install",
        "num": "01",
        "label": "Install",
        "title": "Install the package",
        "desc": "Install with pip or uv on Linux, macOS, or Windows. Core code is MIT-licensed with no AGPL dependencies.",
        "filename": "terminal",
        "code": (
            "pip install \"primateface[rfdetr]\"\n\n"
            "# Core package only: pip install primateface\n"
            "# Or run zero-setup in Google Colab: Docs -> Tutorials"
        ),
    },
    {
        "id": "analyze",
        "num": "02",
        "label": "Analyze",
        "title": "Run on a photo or video",
        "desc": "Detect faces, estimate landmarks, and export results to CSV, COCO, DeepLabCut, SLEAP, or NWB.",
        "filename": "analyze.py",
        "code": (
            "import primateface\n\n"
            "pf = primateface.PrimateFace()\n"
            "faces = pf.analyze(\"macaque.jpg\")\n"
            "print(faces[0].bbox, faces[0].head_pose)"
        ),
    },
    {
        "id": "convert",
        "num": "03",
        "label": "Convert 68 ↔ 48",
        "title": "Convert 68 ↔ 48 landmarks",
        "desc": "Map keypoints between COCO-68 (0–67) and PF-48 (0–47) in pure NumPy on CPU.",
        "filename": "convert.sh",
        "code": (
            "python landmark-converter/convert_coco_68to48.py \\\n"
            "  --model-path models/primateface_68to48_procrustes_krr_v1.0.0.npz \\\n"
            "  --coco-json preds_68kpts.json \\\n"
            "  --image-dir ./images \\\n"
            "  --output-dir ./out_48kpts\n"
            "# Pure NumPy · ~1.3 ms/face on CPU"
        ),
    },
]


def resolve_landmark_csv() -> pathlib.Path:
    for p in LANDMARK_CSV_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"ed_table2_unified_104.csv not found in {LANDMARK_CSV_CANDIDATES}")


def load_landmark_rows() -> List[Dict[str, str]]:
    rows = []
    with resolve_landmark_csv().open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "row": r["row"].strip(),
                "region": r["region"].strip(),
                "name": r["unified_name"].strip(),
                "c68": r["coco68_index"].strip(),
                "d55": r["dlc55_number"].strip(),
                "p48": r["pf48_index"].strip(),
                "src": r["pf48_source"].strip(),
                "defn": r["definition"].strip(),
            })
    return rows


def render_html(
    target: str,
    video_base_url: str,
    thumb_base_url: str,
    docs_base_url: str,
    landmark_img_url: str,
    jekyll_frontmatter: bool = False,
) -> str:
    vb = video_base_url.rstrip("/")
    tb = thumb_base_url.rstrip("/")
    db = docs_base_url.rstrip("/")

    lmk_rows = load_landmark_rows()
    lmk_json = json.dumps(lmk_rows, ensure_ascii=False)
    demos_json = json.dumps(
        [
            {
                **d,
                "video_url": f"{vb}/{d['file']}",
                "thumb_url": f"{tb}/{d['thumb']}",
            }
            for d in DEMOS
        ],
        ensure_ascii=False,
    )
    qs_json = json.dumps(QUICKSTART_STEPS, ensure_ascii=False)

    brand_sub = (
        '<a class="nav-context" href="https://pipeparodi.com/">pipeparodi.com</a>'
        if target == "pipeparodi"
        else '<a class="nav-context" href="https://github.com/KordingLab/PrimateFace">GitHub</a>'
    )

    doc_cards = [
        ("Installation", "Set up via uv or pip on Linux, macOS, or Windows.", f"{db}/getting-started/installation/"),
        ("Quickstart & Colab", "Run inference on photos or video locally or in Google Colab.", f"{db}/getting-started/quickstart/"),
        ("Scope & Limitations", "What PrimateFace is validated to measure and what remains out of scope.", f"{db}/getting-started/scope/"),
        ("Pretrained Models", "Compare RF-DETR-M, ViTPose-L, RTMPose-M, HRNetV2-W18, and ConvNeXt-Small.", f"{db}/guides/models/"),
        ("68 ↔ 48 Conversion", "Use the NumPy Procrustes RBF converter and unified 104-landmark map.", f"{db}/guides/landmark-conversion/"),
        ("Pose Frameworks", "Run weights natively in MMPose, DeepLabCut 3, Lightning Pose 2, or SLEAP-NN.", f"{db}/guides/frameworks/"),
        ("Genus & Attributes", "Classify 69 primate genera and tag 6 observable facial attributes.", f"{db}/guides/genus-and-attributes/"),
        ("Dataset & Licensing", "Explore the 240,241-image corpus, licensing tiers, and hydration guide.", f"{db}/reference/dataset/"),
        ("Reproducibility Map", "Direct index of figures, scripts, checkpoints, and Source Data files.", f"{db}/paper/reproducibility/"),
    ]
    doc_cards_html = "\n".join(
        f"""<a class="bento-link" href="{html.escape(url)}" target="_blank" rel="noopener">
          <h3>{html.escape(title)}</h3>
          <p>{html.escape(desc)}</p>
          <span class="chevron-cta">Read guide <span aria-hidden="true">&#8250;</span></span>
        </a>"""
        for title, desc, url in doc_cards
    )

    bibtex = """@article{parodi2025primateface,
  title   = {PrimateFace: A machine learning resource for automated primate face analysis},
  author  = {Parodi, Felipe and Matelsky, Jordan K. and Lamacchia, Alessandro P. and Segado, Melanie and Jiang, Yaoguang and Regla-Vargas, Alejandra and Sofi, Liala and Kimock, Clare and Waller, Bridget M. and Platt, Michael L. and Kording, Konrad P.},
  journal = {bioRxiv},
  year    = {2025},
  doi     = {10.1101/2025.08.12.669927},
  url     = {https://github.com/KordingLab/PrimateFace}
}"""

    fm = "---\nlayout: null\nsitemap: true\npermalink: /primateface/\n---\n" if jekyll_frontmatter else ""

    return f"""{fm}<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>PrimateFace — Automated Primate Face Analysis</title>
  <meta name="description" content="PrimateFace v1.0.0: 240,241 primate images across 69 genera, cross-species face detection, 68- and 48-point landmarks, and calibrated genus classification.">
  <meta property="og:title" content="PrimateFace — Automated Primate Face Analysis">
  <meta property="og:description" content="Detect primate faces, track 68 or 48 anatomical landmarks, and measure facial kinematics across photos and field video.">
  <meta property="og:image" content="{html.escape(landmark_img_url)}">
  <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'><rect width='32' height='32' rx='8' fill='%231d1d1f'/><text x='50%25' y='55%25' dominant-baseline='middle' text-anchor='middle' fill='white' font-family='-apple-system,sans-serif' font-size='15' font-weight='600'>PF</text></svg>">
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {{
      --bg: #ffffff;
      --surface: #f5f5f7;
      --surface-hover: #ececf0;
      --obsidian: #000000;
      --obsidian-elev: #151517;
      --obsidian-card: #1d1d1f;
      --ink: #1d1d1f;
      --ink-secondary: #515154;
      --ink-tertiary: #86868b;
      --ink-dark: #f5f5f7;
      --ink-dark-muted: #a1a1a6;
      --hairline: rgba(0, 0, 0, 0.08);
      --hairline-strong: rgba(0, 0, 0, 0.14);
      --hairline-dark: rgba(255, 255, 255, 0.12);
      --accent: #0071e3;
      --accent-hover: #0077ed;
      --accent-dark: #2997ff;
      --ease: cubic-bezier(0.25, 0.1, 0.25, 1);
      --radius-lg: 22px;
      --radius-md: 14px;
      --radius-sm: 10px;
      --maxw: 1120px;
      --maxw-wide: 1200px;
      --font-sans: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Inter", "Helvetica Neue", Helvetica, Arial, sans-serif;
      --font-mono: "SF Mono", ui-monospace, "JetBrains Mono", Menlo, Monaco, monospace;
    }}

    *, *::before, *::after {{ box-sizing: border-box; }}
    html {{
      scroll-behavior: smooth;
      font-size: 16px;
      -webkit-text-size-adjust: 100%;
    }}
    body {{
      margin: 0;
      font-family: var(--font-sans);
      color: var(--ink);
      background: var(--bg);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
      text-rendering: optimizeLegibility;
    }}
    a {{ color: inherit; }}

    /* Glass Global Navigation */
    .nav-bar {{
      position: sticky;
      top: 0;
      z-index: 100;
      height: 52px;
      background: rgba(255, 255, 255, 0.78);
      backdrop-filter: saturate(180%) blur(20px);
      -webkit-backdrop-filter: saturate(180%) blur(20px);
      border-bottom: 1px solid var(--hairline);
    }}
    .nav-inner {{
      max-width: var(--maxw-wide);
      height: 100%;
      margin: 0 auto;
      padding: 0 24px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 20px;
    }}
    .nav-left {{
      display: flex;
      align-items: center;
      gap: 12px;
      min-width: 0;
    }}
    .nav-brand {{
      font-size: 1.05rem;
      font-weight: 600;
      letter-spacing: -0.02em;
      text-decoration: none;
      color: var(--ink);
    }}
    .nav-sep {{
      color: var(--hairline-strong);
      font-weight: 300;
      user-select: none;
    }}
    .nav-context {{
      font-size: 0.82rem;
      color: var(--ink-tertiary);
      text-decoration: none;
      transition: color 0.18s var(--ease);
    }}
    .nav-context:hover {{ color: var(--ink); }}

    .nav-links {{
      display: flex;
      align-items: center;
      gap: 26px;
      font-size: 0.82rem;
      font-weight: 400;
      letter-spacing: -0.005em;
    }}
    .nav-links a {{
      color: var(--ink-secondary);
      text-decoration: none;
      transition: color 0.18s var(--ease);
    }}
    .nav-links a:hover {{ color: var(--ink); }}
    .nav-links a.nav-pill {{
      background: var(--accent);
      color: #fff;
      font-weight: 500;
      padding: 6px 14px;
      border-radius: 999px;
      transition: background 0.18s var(--ease);
    }}
    .nav-links a.nav-pill:hover {{ background: var(--accent-hover); color: #fff; }}
    @media (max-width: 780px) {{
      .nav-links a:not(.nav-pill) {{ display: none; }}
    }}

    .container {{
      max-width: var(--maxw);
      margin: 0 auto;
      padding: 0 24px;
    }}
    .container-wide {{
      max-width: var(--maxw-wide);
      margin: 0 auto;
      padding: 0 24px;
    }}

    /* Editorial Hero */
    .hero {{
      padding: clamp(72px, 10vw, 120px) 0 clamp(56px, 7vw, 84px);
      text-align: center;
      background: radial-gradient(900px 420px at 50% 0%, rgba(0, 113, 227, 0.045), transparent 70%), var(--bg);
    }}
    .hero-eyebrow {{
      font-size: 0.85rem;
      font-weight: 600;
      letter-spacing: -0.01em;
      color: var(--ink-tertiary);
      margin-bottom: 18px;
    }}
    .hero h1 {{
      font-size: clamp(2.4rem, 5.4vw, 4.1rem);
      font-weight: 700;
      line-height: 1.06;
      letter-spacing: -0.038em;
      color: var(--ink);
      max-width: 900px;
      margin: 0 auto 22px;
    }}
    .hero-lead {{
      font-size: clamp(1.08rem, 1.8vw, 1.32rem);
      font-weight: 400;
      line-height: 1.48;
      letter-spacing: -0.012em;
      color: var(--ink-secondary);
      max-width: 700px;
      margin: 0 auto 30px;
    }}
    .hero-cta-row {{
      display: flex;
      align-items: center;
      justify-content: center;
      flex-wrap: wrap;
      gap: 22px;
      margin-bottom: 26px;
    }}
    .btn-apple {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      background: var(--accent);
      color: #fff;
      font-size: 1rem;
      font-weight: 500;
      letter-spacing: -0.01em;
      padding: 13px 26px;
      border-radius: 999px;
      text-decoration: none;
      transition: background 0.2s var(--ease), transform 0.2s var(--ease);
    }}
    .btn-apple:hover {{
      background: var(--accent-hover);
      transform: translateY(-1px);
    }}
    .link-apple {{
      display: inline-flex;
      align-items: center;
      gap: 4px;
      color: var(--accent);
      font-size: 1.04rem;
      font-weight: 500;
      letter-spacing: -0.01em;
      text-decoration: none;
    }}
    .link-apple:hover {{ text-decoration: underline; text-underline-offset: 4px; }}
    .hero-links-quiet {{
      display: flex;
      align-items: center;
      justify-content: center;
      flex-wrap: wrap;
      gap: 8px 18px;
      font-size: 0.86rem;
      color: var(--ink-tertiary);
      margin-bottom: 36px;
    }}
    .hero-links-quiet a {{
      color: var(--ink-secondary);
      text-decoration: none;
      transition: color 0.18s var(--ease);
    }}
    .hero-links-quiet a:hover {{ color: var(--accent); }}
    .hero-authors {{
      font-size: 0.84rem;
      line-height: 1.65;
      color: var(--ink-tertiary);
      max-width: 760px;
      margin: 0 auto 48px;
    }}
    .hero-authors strong {{
      color: var(--ink-secondary);
      font-weight: 500;
    }}

    /* Hairline Editorial Fact Strip (No Boxy Cards) */
    .fact-strip {{
      max-width: 780px;
      margin: 0 auto;
      padding-top: 32px;
      border-top: 1px solid var(--hairline);
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 28px;
      text-align: left;
    }}
    @media (max-width: 640px) {{
      .fact-strip {{ grid-template-columns: 1fr; text-align: center; }}
    }}
    .fact-item {{
      padding: 0 8px;
    }}
    .fact-item + .fact-item {{
      border-left: 1px solid var(--hairline);
      padding-left: 28px;
    }}
    @media (max-width: 640px) {{
      .fact-item + .fact-item {{ border-left: 0; padding-left: 8px; border-top: 1px solid var(--hairline); padding-top: 22px; }}
    }}
    .fact-title {{
      font-size: 1.55rem;
      font-weight: 600;
      letter-spacing: -0.03em;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
      line-height: 1.15;
    }}
    .fact-sub {{
      margin-top: 6px;
      font-size: 0.88rem;
      color: var(--ink-secondary);
      line-height: 1.45;
    }}

    /* Cinema Video Showcase (Obsidian) */
    .cinema {{
      background: var(--obsidian);
      color: var(--ink-dark);
      padding: clamp(72px, 8vw, 108px) 0;
    }}
    .cinema-head {{
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 20px;
      margin-bottom: 34px;
    }}
    .sec-eyebrow {{
      font-size: 0.82rem;
      font-weight: 600;
      letter-spacing: -0.005em;
      color: var(--ink-tertiary);
      margin-bottom: 8px;
    }}
    .cinema .sec-eyebrow {{ color: var(--ink-dark-muted); }}
    .sec-title {{
      font-size: clamp(1.9rem, 3.6vw, 2.75rem);
      font-weight: 700;
      letter-spacing: -0.032em;
      line-height: 1.08;
      margin: 0;
    }}
    .sec-sub {{
      font-size: 1.05rem;
      line-height: 1.5;
      color: var(--ink-secondary);
      max-width: 620px;
      margin: 12px 0 0;
      letter-spacing: -0.008em;
    }}
    .cinema .sec-sub {{ color: var(--ink-dark-muted); }}

    /* Apple Segmented Control */
    .segmented {{
      display: inline-flex;
      background: rgba(255, 255, 255, 0.08);
      padding: 3px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.08);
    }}
    .segmented button {{
      background: transparent;
      border: 0;
      color: var(--ink-dark-muted);
      font-family: inherit;
      font-size: 0.82rem;
      font-weight: 500;
      padding: 7px 16px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.2s var(--ease);
    }}
    .segmented button.active {{
      background: #ffffff;
      color: #000000;
    }}

    /* Main Cinema Frame */
    .stage-frame {{
      background: #0a0a0c;
      border-radius: var(--radius-lg);
      overflow: hidden;
      border: 1px solid var(--hairline-dark);
      box-shadow: 0 32px 80px rgba(0, 0, 0, 0.65);
    }}
    .stage-frame video {{
      width: 100%;
      display: block;
      aspect-ratio: 16 / 9;
      background: #000;
    }}

    /* Filmstrip Thumbnail Selector */
    .filmstrip {{
      display: grid;
      grid-template-columns: repeat(6, minmax(0, 1fr));
      gap: 12px;
      margin-top: 18px;
    }}
    @media (max-width: 980px) {{
      .filmstrip {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    }}
    @media (max-width: 560px) {{
      .filmstrip {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .thumb-card {{
      appearance: none;
      background: var(--obsidian-elev);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 12px;
      padding: 6px;
      text-align: left;
      cursor: pointer;
      color: inherit;
      transition: border-color 0.2s var(--ease), transform 0.2s var(--ease), background 0.2s var(--ease);
    }}
    .thumb-card:hover {{
      border-color: rgba(255, 255, 255, 0.26);
      transform: translateY(-2px);
    }}
    .thumb-card.active {{
      border-color: var(--accent-dark);
      background: rgba(41, 151, 255, 0.12);
    }}
    .thumb-img-wrap {{
      position: relative;
      border-radius: 7px;
      overflow: hidden;
      aspect-ratio: 16 / 9;
      background: #000;
    }}
    .thumb-img-wrap img {{
      width: 100%;
      height: 100%;
      object-fit: cover;
      display: block;
      opacity: 0.84;
      transition: opacity 0.2s var(--ease);
    }}
    .thumb-card:hover .thumb-img-wrap img,
    .thumb-card.active .thumb-img-wrap img {{ opacity: 1; }}
    .audio-dot {{
      position: absolute;
      top: 6px;
      right: 6px;
      background: rgba(0, 0, 0, 0.72);
      backdrop-filter: blur(8px);
      color: #fff;
      font-size: 0.65rem;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 999px;
      letter-spacing: 0.01em;
    }}
    .thumb-label {{
      padding: 8px 4px 3px;
    }}
    .thumb-name {{
      font-size: 0.8rem;
      font-weight: 600;
      color: #f5f5f7;
      letter-spacing: -0.01em;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .thumb-sub {{
      font-size: 0.71rem;
      color: var(--ink-dark-muted);
      margin-top: 1px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
    }}

    /* Active Demo Caption + Code Split */
    .stage-details {{
      margin-top: 24px;
      padding: 26px 28px;
      background: var(--obsidian-elev);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 18px;
      display: grid;
      grid-template-columns: minmax(0, 1.05fr) minmax(0, 0.95fr);
      gap: 28px;
      align-items: center;
    }}
    @media (max-width: 860px) {{
      .stage-details {{ grid-template-columns: 1fr; padding: 22px; }}
    }}
    .stage-kicker {{
      font-size: 0.78rem;
      font-weight: 500;
      color: var(--accent-dark);
      margin-bottom: 6px;
    }}
    .stage-details h3 {{
      margin: 0 0 10px;
      font-size: 1.35rem;
      font-weight: 600;
      letter-spacing: -0.022em;
      color: #fff;
      line-height: 1.2;
    }}
    .stage-details p {{
      margin: 0 0 12px;
      font-size: 0.92rem;
      line-height: 1.58;
      color: var(--ink-dark-muted);
    }}
    .stage-credit {{
      font-size: 0.76rem;
      color: #6e6e73;
    }}

    /* Minimal Code Window */
    .code-panel {{
      position: relative;
      background: #0a0a0c;
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 12px;
      padding: 16px 18px;
      overflow-x: auto;
    }}
    .code-panel pre {{
      margin: 0;
      font-family: var(--font-mono);
      font-size: 0.8rem;
      line-height: 1.62;
      color: #e5e5ea;
      white-space: pre;
    }}
    .copy-pill {{
      position: absolute;
      top: 10px;
      right: 10px;
      background: rgba(255, 255, 255, 0.08);
      color: #d1d1d6;
      border: 0;
      border-radius: 999px;
      padding: 4px 11px;
      font-family: var(--font-sans);
      font-size: 0.72rem;
      font-weight: 500;
      cursor: pointer;
      transition: background 0.18s var(--ease), color 0.18s var(--ease);
    }}
    .copy-pill:hover {{ background: rgba(255, 255, 255, 0.16); color: #fff; }}

    /* Gallery Mode */
    .gallery-grid {{
      display: none;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 22px;
    }}
    @media (max-width: 780px) {{
      .gallery-grid {{ grid-template-columns: 1fr; }}
    }}
    .gallery-grid.visible {{ display: grid; }}
    .stage-wrap.hidden {{ display: none; }}
    .gallery-card {{
      background: var(--obsidian-elev);
      border: 1px solid rgba(255, 255, 255, 0.08);
      border-radius: 18px;
      overflow: hidden;
    }}
    .gallery-card video {{
      width: 100%;
      aspect-ratio: 16 / 9;
      display: block;
      background: #000;
    }}
    .gallery-card-body {{
      padding: 18px 20px 22px;
    }}
    .gallery-card-body .meta {{
      font-size: 0.75rem;
      font-weight: 500;
      color: var(--accent-dark);
      margin-bottom: 4px;
    }}
    .gallery-card-body h4 {{
      margin: 0 0 8px;
      font-size: 1.05rem;
      font-weight: 600;
      letter-spacing: -0.015em;
      color: #fff;
    }}
    .gallery-card-body p {{
      margin: 0;
      font-size: 0.86rem;
      line-height: 1.55;
      color: var(--ink-dark-muted);
    }}

    /* Light Sections */
    .band {{
      padding: clamp(72px, 8vw, 108px) 0;
    }}
    .band-soft {{
      background: var(--surface);
    }}

    /* Interactive Quickstart (Apple Developer Layout) */
    .qs-shell {{
      margin-top: 38px;
      display: grid;
      grid-template-columns: minmax(260px, 0.85fr) minmax(0, 1.15fr);
      gap: 28px;
      align-items: start;
    }}
    @media (max-width: 820px) {{
      .qs-shell {{ grid-template-columns: 1fr; }}
    }}
    .qs-steps {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .qs-step-btn {{
      appearance: none;
      background: transparent;
      border: 0;
      border-radius: var(--radius-md);
      padding: 18px 20px;
      text-align: left;
      cursor: pointer;
      font-family: inherit;
      transition: background 0.2s var(--ease);
    }}
    .qs-step-btn:hover {{ background: rgba(0, 0, 0, 0.035); }}
    .qs-step-btn.active {{
      background: #ffffff;
      box-shadow: 0 4px 20px rgba(0, 0, 0, 0.06);
    }}
    .qs-step-num {{
      font-size: 0.74rem;
      font-weight: 600;
      color: var(--accent);
      font-variant-numeric: tabular-nums;
      margin-bottom: 4px;
    }}
    .qs-step-title {{
      font-size: 1.04rem;
      font-weight: 600;
      letter-spacing: -0.015em;
      color: var(--ink);
      margin-bottom: 4px;
    }}
    .qs-step-desc {{
      font-size: 0.87rem;
      line-height: 1.48;
      color: var(--ink-secondary);
    }}

    .mac-window {{
      background: #141416;
      border-radius: 18px;
      overflow: hidden;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.14);
      border: 1px solid rgba(0, 0, 0, 0.12);
    }}
    .mac-titlebar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 13px 18px;
      background: #1c1c1e;
      border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    }}
    .mac-dots {{
      display: flex;
      gap: 7px;
    }}
    .mac-dots span {{
      width: 11px;
      height: 11px;
      border-radius: 50%;
      background: rgba(255, 255, 255, 0.16);
    }}
    .mac-filename {{
      font-family: var(--font-mono);
      font-size: 0.76rem;
      color: #8e8e93;
    }}
    .mac-copy {{
      background: rgba(255, 255, 255, 0.08);
      color: #e5e5ea;
      border: 0;
      border-radius: 999px;
      padding: 4px 12px;
      font-family: var(--font-sans);
      font-size: 0.72rem;
      font-weight: 500;
      cursor: pointer;
    }}
    .mac-copy:hover {{ background: rgba(255, 255, 255, 0.16); color: #fff; }}
    .mac-body {{
      padding: 26px 24px 30px;
      overflow-x: auto;
    }}
    .mac-body pre {{
      margin: 0;
      font-family: var(--font-mono);
      font-size: 0.88rem;
      line-height: 1.72;
      color: #f5f5f7;
    }}

    /* Landmark Map & Spotlight Dictionary */
    .map-frame {{
      margin-top: 34px;
      background: #ffffff;
      border-radius: var(--radius-lg);
      padding: clamp(14px, 2.5vw, 28px);
      border: 1px solid var(--hairline);
      box-shadow: 0 12px 40px rgba(0, 0, 0, 0.04);
    }}
    .map-frame img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 10px;
    }}

    .dict-shell {{
      margin-top: 34px;
    }}
    .dict-toolbar {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 14px;
      margin-bottom: 14px;
    }}
    .search-field {{
      position: relative;
      flex: 1;
      min-width: 240px;
      max-width: 440px;
    }}
    .search-field svg {{
      position: absolute;
      left: 14px;
      top: 50%;
      transform: translateY(-50%);
      width: 16px;
      height: 16px;
      color: var(--ink-tertiary);
      pointer-events: none;
    }}
    .search-field input {{
      width: 100%;
      padding: 10px 14px 10px 38px;
      border-radius: 999px;
      border: 1px solid var(--hairline-strong);
      background: var(--surface);
      font-family: inherit;
      font-size: 0.88rem;
      color: var(--ink);
      outline: none;
      transition: background 0.18s var(--ease), border-color 0.18s var(--ease);
    }}
    .search-field input:focus {{
      background: #fff;
      border-color: var(--accent);
    }}
    .dict-count {{
      font-size: 0.82rem;
      color: var(--ink-tertiary);
      font-variant-numeric: tabular-nums;
    }}
    .region-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-bottom: 16px;
    }}
    .region-pill {{
      appearance: none;
      border: 0;
      background: var(--surface);
      color: var(--ink-secondary);
      font-family: inherit;
      font-size: 0.78rem;
      font-weight: 500;
      padding: 6px 13px;
      border-radius: 999px;
      cursor: pointer;
      transition: all 0.16s var(--ease);
    }}
    .region-pill:hover {{ background: var(--surface-hover); color: var(--ink); }}
    .region-pill.active {{ background: var(--ink); color: #fff; }}

    .dict-scroll {{
      max-height: 390px;
      overflow-y: auto;
      border-radius: var(--radius-md);
      border: 1px solid var(--hairline);
      background: #fff;
    }}
    table.dict-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.84rem;
    }}
    table.dict-table thead th {{
      position: sticky;
      top: 0;
      z-index: 2;
      background: rgba(245, 245, 247, 0.96);
      backdrop-filter: blur(8px);
      color: var(--ink-secondary);
      font-size: 0.74rem;
      font-weight: 600;
      letter-spacing: 0.01em;
      text-align: left;
      padding: 11px 14px;
      border-bottom: 1px solid var(--hairline);
    }}
    table.dict-table tbody td {{
      padding: 10px 14px;
      border-bottom: 1px solid var(--hairline);
      vertical-align: top;
      color: var(--ink-secondary);
    }}
    table.dict-table tbody tr:last-child td {{ border-bottom: 0; }}
    table.dict-table tbody tr:hover td {{ background: #fafafa; }}
    .lmk-name {{ color: var(--ink); font-weight: 500; }}
    .mono-num {{
      font-family: var(--font-mono);
      font-size: 0.8rem;
      font-weight: 500;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
    }}
    .mono-muted {{ color: var(--ink-tertiary); }}

    /* Bento Docs Grid */
    .bento-grid {{
      margin-top: 38px;
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 16px;
    }}
    @media (max-width: 900px) {{
      .bento-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    @media (max-width: 580px) {{
      .bento-grid {{ grid-template-columns: 1fr; }}
    }}
    .bento-link {{
      display: flex;
      flex-direction: column;
      background: #ffffff;
      border-radius: 18px;
      padding: 26px 26px 24px;
      text-decoration: none;
      transition: transform 0.22s var(--ease), box-shadow 0.22s var(--ease);
    }}
    .bento-link:hover {{
      transform: translateY(-3px);
      box-shadow: 0 16px 36px rgba(0, 0, 0, 0.07);
    }}
    .bento-link h3 {{
      margin: 0 0 8px;
      font-size: 1.08rem;
      font-weight: 600;
      letter-spacing: -0.018em;
      color: var(--ink);
    }}
    .bento-link p {{
      margin: 0 0 16px;
      font-size: 0.88rem;
      line-height: 1.5;
      color: var(--ink-secondary);
      flex: 1;
    }}
    .chevron-cta {{
      font-size: 0.86rem;
      font-weight: 500;
      color: var(--accent);
    }}

    /* Clean Typographic Scope Columns */
    .scope-columns {{
      margin-top: 40px;
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 36px;
      border-top: 1px solid var(--hairline);
      padding-top: 34px;
    }}
    @media (max-width: 820px) {{
      .scope-columns {{ grid-template-columns: 1fr; gap: 30px; }}
    }}
    .scope-col h3 {{
      display: flex;
      align-items: center;
      gap: 9px;
      margin: 0 0 14px;
      font-size: 1.06rem;
      font-weight: 600;
      letter-spacing: -0.018em;
      color: var(--ink);
    }}
    .scope-icon {{
      width: 20px;
      height: 20px;
      flex-shrink: 0;
    }}
    .scope-col ul {{
      list-style: none;
      margin: 0;
      padding: 0;
    }}
    .scope-col li {{
      position: relative;
      padding-left: 16px;
      margin-bottom: 10px;
      font-size: 0.91rem;
      line-height: 1.52;
      color: var(--ink-secondary);
    }}
    .scope-col li::before {{
      content: "";
      position: absolute;
      left: 0;
      top: 0.62em;
      width: 5px;
      height: 5px;
      border-radius: 50%;
      background: var(--hairline-strong);
    }}
    .scope-col li strong {{
      color: var(--ink);
      font-weight: 500;
    }}

    /* Citation */
    .cite-box {{
      margin-top: 28px;
      position: relative;
      background: #141416;
      border-radius: 16px;
      padding: 22px 24px;
      overflow-x: auto;
    }}
    .cite-box pre {{
      margin: 0;
      font-family: var(--font-mono);
      font-size: 0.8rem;
      line-height: 1.65;
      color: #e5e5ea;
    }}
    .resource-row {{
      margin-top: 22px;
      display: flex;
      flex-wrap: wrap;
      gap: 10px 24px;
      font-size: 0.9rem;
    }}
    .resource-row a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 500;
    }}
    .resource-row a:hover {{ text-decoration: underline; text-underline-offset: 4px; }}

    /* Quiet Apple Footer */
    footer {{
      border-top: 1px solid var(--hairline);
      padding: 36px 0 48px;
      background: var(--surface);
      font-size: 0.8rem;
      color: var(--ink-tertiary);
    }}
    .footer-inner {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 12px 24px;
    }}
    footer a {{
      color: var(--ink-secondary);
      text-decoration: none;
    }}
    footer a:hover {{ color: var(--ink); text-decoration: underline; }}

    /* Crisp instantaneous scroll without opacity lag */
  </style>
</head>
<body>
  <header class="nav-bar">
    <div class="nav-inner">
      <div class="nav-left">
        <a class="nav-brand" href="#">PrimateFace</a>
        <span class="nav-sep" aria-hidden="true">/</span>
        {brand_sub}
      </div>
      <nav class="nav-links" aria-label="Primary">
        <a href="#demos">Demos</a>
        <a href="#quickstart">Quickstart</a>
        <a href="#landmarks">Landmarks</a>
        <a href="#docs">Docs</a>
        <a href="#scope">Scope</a>
        <a href="#cite">Cite</a>
        <a class="nav-pill" href="{html.escape(db)}/" target="_blank" rel="noopener">Documentation</a>
      </nav>
    </div>
  </header>

  <main>
    <!-- Hero -->
    <section class="hero">
      <div class="container">
        <div class="hero-eyebrow">PrimateFace &middot; v1.0.0</div>
        <h1>Automated face analysis across the primate order.</h1>
        <p class="hero-lead">
          Detect faces, track facial anatomical landmarks, classify genera, and measure facial kinematics
          across photos and video. PrimateFace is designed for primatologists, neuroscientists, and ML researchers.
        </p>
        <div class="hero-cta-row">
          <a class="btn-apple" href="#demos">Watch video demos</a>
          <a class="link-apple" href="{html.escape(db)}/" target="_blank" rel="noopener">Read documentation <span aria-hidden="true">&#8250;</span></a>
        </div>
        <div class="hero-links-quiet">
          <a href="https://pypi.org/project/primateface/" target="_blank" rel="noopener">PyPI (v1.0.0)</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://github.com/KordingLab/PrimateFace" target="_blank" rel="noopener">GitHub (MIT)</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://doi.org/10.5281/zenodo.24690050" target="_blank" rel="noopener">Zenodo Archive</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://doi.org/10.24433/CO.7043334.v1" target="_blank" rel="noopener">Code Ocean</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://huggingface.co/fparodi/primateface-models" target="_blank" rel="noopener">HF Models</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://huggingface.co/datasets/fparodi/PrimateFace" target="_blank" rel="noopener">HF Dataset</a>
          <span aria-hidden="true">&middot;</span>
          <a href="https://www.biorxiv.org/content/10.1101/2025.08.12.669927" target="_blank" rel="noopener">bioRxiv Preprint</a>
        </div>
        <div class="hero-authors">
          <strong>Felipe Parodi</strong>, Jordan K. Matelsky, Alessandro P. Lamacchia, Melanie Segado, Yaoguang Jiang,
          Alejandra Regla-Vargas, Liala Sofi, Clare Kimock, Bridget M. Waller, <strong>Michael L. Platt</strong> &amp; <strong>Konrad P. Kording</strong>
          <br>University of Pennsylvania &middot; Kording Lab &amp; Platt Lab
        </div>

        <div class="fact-strip">
          <div class="fact-item">
            <div class="fact-title">240,241 real images</div>
            <div class="fact-sub">291,231 verified faces spanning 69 primate genera and all 6 superfamilies.</div>
          </div>
          <div class="fact-item">
            <div class="fact-title">Available via</div>
            <div class="fact-sub">PyPI, MMPose, DeepLabCut 3, Lightning Pose 2, SLEAP&#8209;NN, Zenodo, and Hugging Face.</div>
          </div>
        </div>
      </div>
    </section>

    <!-- Cinema Video Demo Showcase -->
    <section class="cinema" id="demos">
      <div class="container-wide">
        <div class="cinema-head">
          <div>
            <div class="sec-eyebrow">Demos</div>
            <h2 class="sec-title">Video examples.</h2>
            <p class="sec-sub">Outputs from PrimateFace v1.0.0 across face detection, 68- and 48-point landmarks, wild howler vocalizations, genus classification, and video tracking.</p>
          </div>
          <div class="segmented" role="tablist" aria-label="Demo layout">
            <button id="btnStage" class="active" role="tab" aria-selected="true" onclick="setDemoView('single')">Stage</button>
            <button id="btnGallery" role="tab" aria-selected="false" onclick="setDemoView('grid')">All 6</button>
          </div>
        </div>

        <div id="stageWrap" class="stage-wrap">
          <div class="stage-frame">
            <video id="mainVideo" controls playsinline preload="metadata"></video>
          </div>

          <div class="filmstrip" id="filmstrip" role="tablist" aria-label="Select demo video"></div>

          <div class="stage-details">
            <div>
              <div class="stage-kicker" id="demoKicker"></div>
              <h3 id="demoTitle"></h3>
              <p id="demoSummary"></p>
              <div class="stage-credit" id="demoCredit"></div>
            </div>
            <div class="code-panel">
              <button class="copy-pill" onclick="copyText(document.getElementById('demoCode').innerText, this)">Copy</button>
              <pre id="demoCode"></pre>
            </div>
          </div>
        </div>

        <div id="galleryGrid" class="gallery-grid"></div>
      </div>
    </section>

    <!-- Quickstart -->
    <section class="band band-soft" id="quickstart">
      <div class="container reveal">
        <div class="sec-eyebrow">Get started</div>
        <h2 class="sec-title">Install PrimateFace.</h2>
        <p class="sec-sub">Model weights download automatically on first run. You do not need the full image dataset to run inference on your own photos or video.</p>

        <div class="qs-shell">
          <div class="qs-steps" id="qsSteps"></div>
          <div class="mac-window">
            <div class="mac-titlebar">
              <div class="mac-dots" aria-hidden="true"><span></span><span></span><span></span></div>
              <span class="mac-filename" id="qsFilename">terminal</span>
              <button class="mac-copy" onclick="copyText(document.getElementById('qsCode').innerText, this)">Copy</button>
            </div>
            <div class="mac-body">
              <pre id="qsCode"></pre>
            </div>
          </div>
        </div>
      </div>
    </section>

    <!-- 68 & 48 Reference Map + Searchable 104-Landmark Dictionary -->
    <section class="band" id="landmarks">
      <div class="container reveal">
        <div class="sec-eyebrow">Landmarks</div>
        <h2 class="sec-title">68-point and 48-point reference.</h2>
        <p class="sec-sub">0-based indices for COCO-68 (0–67), PF-48 (0–47), and 1-based indices for DeepLabCut-55 (1–55), with a searchable 104-landmark table.</p>

        <div class="map-frame">
          <img src="{html.escape(landmark_img_url)}" alt="0-based numbered COCO-68 (0-67) and PF-48 (0-47) facial landmark reference maps">
        </div>

        <div class="dict-shell">
          <div class="dict-toolbar">
            <div class="search-field">
              <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" aria-hidden="true">
                <circle cx="9" cy="9" r="6"></circle>
                <path d="M13.5 13.5L17 17" stroke-linecap="round"></path>
              </svg>
              <input id="dictSearch" type="search" placeholder="Filter by index (e.g. 36, 48), name (eye, philtrum), or definition">
            </div>
            <div class="dict-count" id="dictCount">104 of 104 landmarks</div>
          </div>

          <div class="region-pills" id="regionPills"></div>

          <div class="dict-scroll">
            <table class="dict-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Region</th>
                  <th>Anatomical name</th>
                  <th>COCO-68</th>
                  <th>DLC-55</th>
                  <th>PF-48</th>
                  <th>PF-48 source</th>
                  <th>Definition</th>
                </tr>
              </thead>
              <tbody id="dictBody"></tbody>
            </table>
          </div>
        </div>
      </div>
    </section>

    <!-- Documentation Bento Hub -->
    <section class="band band-soft" id="docs">
      <div class="container reveal">
        <div class="sec-eyebrow">Documentation</div>
        <h2 class="sec-title">Guides and reference.</h2>
        <p class="sec-sub">Installation, model selection, landmark conversion, framework integration, and API documentation.</p>

        <div class="bento-grid">
          {doc_cards_html}
        </div>
      </div>
    </section>

    <!-- Simplified Scope -->
    <section class="band" id="scope">
      <div class="container reveal">
        <div class="sec-eyebrow">Scope</div>
        <h2 class="sec-title">What PrimateFace measures.</h2>
        <p class="sec-sub">Included measurements, downstream workflows that require domain data, and tasks outside scope.</p>

        <div class="scope-columns">
          <div class="scope-col">
            <h3>
              <svg class="scope-icon" viewBox="0 0 20 20" fill="none" stroke="#0071e3" stroke-width="1.8" aria-hidden="true">
                <circle cx="10" cy="10" r="8"></circle>
                <path d="M6.8 10.2l2.1 2.1 4.3-4.6" stroke-linecap="round" stroke-linejoin="round"></path>
              </svg>
              Included
            </h3>
            <ul>
              <li>Cross-species ear-excluded face detection</li>
              <li>68-point facial landmarks &amp; 68 &harr; 48 conversion</li>
              <li>69-genus classification &amp; 6 observable attributes</li>
              <li>Frame-by-frame kinematics, head pose &amp; export (CSV, COCO, DLC, SLEAP, NWB)</li>
            </ul>
          </div>

          <div class="scope-col">
            <h3>
              <svg class="scope-icon" viewBox="0 0 20 20" fill="none" stroke="#1d1d1f" stroke-width="1.8" aria-hidden="true">
                <circle cx="10" cy="10" r="8"></circle>
                <path d="M10 6.5v7M6.5 10h7" stroke-linecap="round"></path>
              </svg>
              With domain data
            </h3>
            <ul>
              <li><strong>Individual ID:</strong> pair eye-aligned crops with a labeled gallery</li>
              <li><strong>Vocal–motor tracking:</strong> pair mouth kinematics with field audio</li>
              <li><strong>Comparative morphometrics:</strong> compare facial geometry across genera</li>
            </ul>
          </div>

          <div class="scope-col">
            <h3>
              <svg class="scope-icon" viewBox="0 0 20 20" fill="none" stroke="#86868b" stroke-width="1.8" aria-hidden="true">
                <circle cx="10" cy="10" r="8"></circle>
                <path d="M6.8 10h6.4" stroke-linecap="round"></path>
              </svg>
              Out of scope
            </h3>
            <ul>
              <li>Emotion, pain, or FACS action-unit decoding</li>
              <li>Monocular eye gaze or 3D face reconstruction</li>
              <li>Ear / pinna landmarks (use DLC-55 when needed)</li>
              <li>Sub-genus species ID or multi-animal ID tracking across gaps</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- Citation -->
    <section class="band band-soft" id="cite">
      <div class="container reveal">
        <div class="sec-eyebrow">Citation</div>
        <h2 class="sec-title">Cite PrimateFace.</h2>
        <p class="sec-sub">Code is MIT-licensed. Core model weights are released under Apache-2.0 or BSD-3-Clause.</p>

        <div class="cite-box">
          <button class="copy-pill" onclick="copyText(this.nextElementSibling.innerText, this)">Copy BibTeX</button>
          <pre>{html.escape(bibtex)}</pre>
        </div>

        <div class="resource-row">
          <a href="https://pypi.org/project/primateface/" target="_blank" rel="noopener">PyPI Package &#8250;</a>
          <a href="https://github.com/KordingLab/PrimateFace" target="_blank" rel="noopener">GitHub Repository &#8250;</a>
          <a href="{html.escape(db)}/" target="_blank" rel="noopener">Full Documentation &#8250;</a>
          <a href="https://doi.org/10.5281/zenodo.24690050" target="_blank" rel="noopener">Zenodo Archive &#8250;</a>
          <a href="https://doi.org/10.24433/CO.7043334.v1" target="_blank" rel="noopener">Code Ocean Capsule &#8250;</a>
          <a href="https://huggingface.co/fparodi/primateface-models" target="_blank" rel="noopener">Hugging Face Models &#8250;</a>
          <a href="https://huggingface.co/datasets/fparodi/PrimateFace" target="_blank" rel="noopener">Hugging Face Dataset &#8250;</a>
          <a href="https://www.biorxiv.org/content/10.1101/2025.08.12.669927" target="_blank" rel="noopener">bioRxiv Preprint &#8250;</a>
        </div>
      </div>
    </section>
  </main>

  <footer>
    <div class="container footer-inner">
      <div>
        Maintained by the <a href="https://kordinglab.com/">Kording Lab</a> &amp; <a href="https://www.drmichaelplatt.com/">Platt Lab</a>, University of Pennsylvania.
      </div>
      <div>
        <a href="https://kordinglab.com/PrimateFace/">kordinglab.com/PrimateFace</a>
        &middot;
        <a href="https://pipeparodi.com/primateface/">pipeparodi.com/primateface</a>
        &middot;
        <a href="mailto:primateface@gmail.com">primateface@gmail.com</a>
      </div>
    </div>
  </footer>

  <script>
    const DEMOS = {demos_json};
    const QUICKSTART = {qs_json};
    const LANDMARKS = {lmk_json};

    const REGION_LABELS = [
      ["", "All (104)"],
      ["jaw_contour", "Jaw"],
      ["contour", "Contour"],
      ["brows", "Brows"],
      ["eyes", "Eyes"],
      ["nose", "Nose"],
      ["mouth", "Outer mouth"],
      ["mouth_inner", "Inner mouth"],
      ["ears", "Ears (DLC-55)"],
      ["head", "Head"],
      ["neck", "Neck"],
    ];

    let activeDemo = 0;
    let activeRegion = "";

    function selectDemo(idx, autoplay) {{
      activeDemo = idx;
      const d = DEMOS[idx];
      document.querySelectorAll('.thumb-card').forEach((el, i) => {{
        const on = i === idx;
        el.classList.toggle('active', on);
        el.setAttribute('aria-selected', on ? 'true' : 'false');
      }});
      const vid = document.getElementById('mainVideo');
      vid.pause();
      vid.src = d.video_url;
      vid.poster = d.thumb_url;
      vid.muted = !!d.muted_default;
      vid.loop = !d.has_audio;
      vid.load();
      if (autoplay) {{
        vid.play().catch(() => {{}});
      }}
      document.getElementById('demoKicker').textContent = `${{d.num}} · ${{d.subtitle}}`;
      document.getElementById('demoTitle').textContent = d.title;
      document.getElementById('demoSummary').textContent = d.summary;
      document.getElementById('demoCode').textContent = d.code;
      document.getElementById('demoCredit').textContent = d.credit;
    }}

    function setDemoView(mode) {{
      const isGrid = mode === 'grid';
      document.getElementById('btnStage').classList.toggle('active', !isGrid);
      document.getElementById('btnGallery').classList.toggle('active', isGrid);
      document.getElementById('btnStage').setAttribute('aria-selected', !isGrid ? 'true' : 'false');
      document.getElementById('btnGallery').setAttribute('aria-selected', isGrid ? 'true' : 'false');
      document.getElementById('stageWrap').classList.toggle('hidden', isGrid);
      document.getElementById('galleryGrid').classList.toggle('visible', isGrid);
      if (isGrid) document.getElementById('mainVideo').pause();
    }}

    function selectQuickstart(idx) {{
      const s = QUICKSTART[idx];
      document.querySelectorAll('.qs-step-btn').forEach((el, i) => el.classList.toggle('active', i === idx));
      document.getElementById('qsFilename').textContent = s.filename;
      document.getElementById('qsCode').textContent = s.code;
    }}

    function copyText(txt, btn) {{
      navigator.clipboard.writeText(txt).then(() => {{
        const prev = btn.textContent;
        btn.textContent = 'Copied';
        setTimeout(() => {{ btn.textContent = prev; }}, 1400);
      }});
    }}

    function renderDict() {{
      const q = document.getElementById('dictSearch').value.trim().toLowerCase();
      const filtered = LANDMARKS.filter(r => {{
        if (activeRegion && r.region !== activeRegion) return false;
        if (!q) return true;
        return (
          r.name.toLowerCase().includes(q) ||
          r.defn.toLowerCase().includes(q) ||
          r.c68 === q || r.d55 === q || r.p48 === q ||
          r.region.toLowerCase().includes(q)
        );
      }});
      document.getElementById('dictCount').textContent = `${{filtered.length}} of ${{LANDMARKS.length}} landmarks`;
      document.getElementById('dictBody').innerHTML = filtered.map(r => `
        <tr>
          <td class="mono-muted">${{r.row}}</td>
          <td>${{r.region}}</td>
          <td class="lmk-name">${{r.name}}</td>
          <td class="mono-num">${{r.c68 !== '' ? r.c68 : '<span class="mono-muted">—</span>'}}</td>
          <td class="mono-num">${{r.d55 !== '' ? r.d55 : '<span class="mono-muted">—</span>'}}</td>
          <td class="mono-num">${{r.p48 !== '' ? r.p48 : '<span class="mono-muted">—</span>'}}</td>
          <td>${{r.src || '<span class="mono-muted">—</span>'}}</td>
          <td>${{r.defn}}</td>
        </tr>
      `).join('');
    }}

    // Build filmstrip & gallery
    const stripEl = document.getElementById('filmstrip');
    const galleryEl = document.getElementById('galleryGrid');
    DEMOS.forEach((d, idx) => {{
      const btn = document.createElement('button');
      btn.className = 'thumb-card';
      btn.setAttribute('role', 'tab');
      btn.innerHTML = `
        <div class="thumb-img-wrap">
          <img src="${{d.thumb_url}}" alt="${{d.short}}" decoding="async">
          ${{d.has_audio ? '<span class="audio-dot">Sound</span>' : ''}}
        </div>
        <div class="thumb-label">
          <div class="thumb-name">${{d.short}}</div>
          <div class="thumb-sub">${{d.subtitle}}</div>
        </div>
      `;
      btn.onclick = () => selectDemo(idx, true);
      stripEl.appendChild(btn);

      const card = document.createElement('article');
      card.className = 'gallery-card';
      card.innerHTML = `
        <video controls playsinline preload="metadata" poster="${{d.thumb_url}}" src="${{d.video_url}}"></video>
        <div class="gallery-card-body">
          <div class="meta">${{d.num}} · ${{d.subtitle}}</div>
          <h4>${{d.title}}</h4>
          <p>${{d.summary}}</p>
        </div>
      `;
      galleryEl.appendChild(card);
    }});

    // Build Quickstart step selector
    const qsEl = document.getElementById('qsSteps');
    QUICKSTART.forEach((s, idx) => {{
      const b = document.createElement('button');
      b.className = 'qs-step-btn';
      b.innerHTML = `
        <div class="qs-step-num">${{s.num}} · ${{s.label}}</div>
        <div class="qs-step-title">${{s.title}}</div>
        <div class="qs-step-desc">${{s.desc}}</div>
      `;
      b.onclick = () => selectQuickstart(idx);
      qsEl.appendChild(b);
    }});

    // Build region filter pills
    const pillsEl = document.getElementById('regionPills');
    REGION_LABELS.forEach(([key, label]) => {{
      const p = document.createElement('button');
      p.className = 'region-pill' + (key === '' ? ' active' : '');
      p.textContent = label;
      p.onclick = () => {{
        activeRegion = key;
        document.querySelectorAll('.region-pill').forEach(el => el.classList.toggle('active', el === p));
        renderDict();
      }};
      pillsEl.appendChild(p);
    }});

    // Keyboard navigation between demos when stage is visible
    document.addEventListener('keydown', (e) => {{
      if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA') return;
      if (document.getElementById('stageWrap').classList.contains('hidden')) return;
      if (e.key === 'ArrowRight') selectDemo((activeDemo + 1) % DEMOS.length, false);
      if (e.key === 'ArrowLeft') selectDemo((activeDemo - 1 + DEMOS.length) % DEMOS.length, false);
    }});

    // Subtle scroll reveal
    if ('IntersectionObserver' in window) {{
      const obs = new IntersectionObserver((entries) => {{
        entries.forEach(en => {{
          if (en.isIntersecting) {{
            en.target.classList.add('in');
            obs.unobserve(en.target);
          }}
        }});
      }}, {{ threshold: 0.08 }});
      document.querySelectorAll('.reveal').forEach(el => obs.observe(el));
    }} else {{
      document.querySelectorAll('.reveal').forEach(el => el.classList.add('in'));
    }}

    selectDemo(0, false);
    selectQuickstart(0);
    renderDict();
    document.getElementById('dictSearch').addEventListener('input', renderDict);
  </script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["preview", "kordinglab", "pipeparodi"], default="preview")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--video-base-url", default=None)
    ap.add_argument("--thumb-base-url", default=None)
    ap.add_argument("--docs-base-url", default="https://kordinglab.com/PrimateFace/docs")
    ap.add_argument("--landmark-img-url", default=None)
    ap.add_argument("--jekyll-frontmatter", action="store_true")
    args = ap.parse_args()

    is_preview = args.target == "preview"
    video_base = args.video_base_url or ("/videos" if is_preview else HF_DEMO_BASE)
    thumb_base = args.thumb_base_url or ("/thumbs" if is_preview else f"{HF_DEMO_BASE}/thumbs")
    landmark_img = args.landmark_img_url or (
        "/assets/landmark_map_68_48.png" if is_preview else f"{HF_DEMO_BASE}/landmark_map_68_48.png"
    )
    use_fm = args.jekyll_frontmatter or (args.target == "pipeparodi")

    html_out = render_html(
        target=args.target,
        video_base_url=video_base,
        thumb_base_url=thumb_base,
        docs_base_url=args.docs_base_url,
        landmark_img_url=landmark_img,
        jekyll_frontmatter=use_fm,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html_out, encoding="utf-8")
    print(f"Built {args.out} ({len(html_out):,} bytes, target={args.target})")


if __name__ == "__main__":
    main()
