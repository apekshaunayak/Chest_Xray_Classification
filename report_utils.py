"""Grad-CAM visualization, explanation generator, and PDF report builder.

Uses only already-installed packages (TensorFlow, NumPy, Pillow) and Python
stdlib so no extra dependencies (OpenCV, matplotlib, reportlab) are required.
"""

from datetime import datetime, timezone
import io
import secrets
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image
from reportlab.graphics.shapes import Drawing, Rect
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# Cache the sub-model that exposes DenseNet121's final conv feature map ('relu')
_conv_submodel_cache = {}


def generate_report_code():
    """Generate a unique, readable Report ID: RPT-YYYYMMDD-XXXXXXXX."""
    date_part = datetime.now(timezone.utc).strftime("%Y%m%d")
    rand_part = secrets.token_hex(4).upper()
    return f"RPT-{date_part}-{rand_part}"


def _jet_colormap(norm_map):
    """Map values in [0, 1] to smooth RGB Jet-style heatmap (float32 0..255)."""
    v = np.clip(norm_map, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1) * 255.0


def _build_overlay_image(orig_rgb_pil, cam_2d, target_size=None, alpha=0.40):
    """Blend a [0, 1] Grad-CAM map onto the original RGB X-ray at exact matching size."""
    base_rgb = orig_rgb_pil.convert("RGB")
    out_size = target_size if target_size is not None else base_rgb.size
    base = base_rgb if base_rgb.size == out_size else base_rgb.resize(out_size, Image.BILINEAR)
    base_arr = np.asarray(base, dtype=np.float32)

    cam_uint8 = np.uint8(np.clip(cam_2d, 0.0, 1.0) * 255.0)
    cam_resized = Image.fromarray(cam_uint8, mode="L").resize(out_size, Image.BICUBIC)
    cam_norm = np.asarray(cam_resized, dtype=np.float32) / 255.0

    # Emphasize hotter activation regions smoothly without obscuring lung anatomy
    heat_rgb = _jet_colormap(cam_norm)
    weight = (alpha * np.clip(cam_norm * 1.15, 0.0, 1.0))[..., np.newaxis]
    blended = base_arr * (1.0 - weight) + heat_rgb * weight
    return Image.fromarray(np.uint8(np.clip(blended, 0, 255)), mode="RGB")


def predict_with_gradcam(model, batch_raw_float32, orig_rgb_pil):
    """Run single-pass DenseNet121 inference + exact Grad-CAM overlay.

    Accepts raw float32 [0, 255] RGB shape (1, 224, 224, 3).
    Runs saved preprocessing layers (densenet_rescale + densenet_normalize)
    exactly ONCE. Returns (probs_1d_float64, gradcam_pil_or_None).
    """
    import tensorflow as tf
    from tensorflow import keras

    # Fast exact path: single forward+backward pass through nested densenet121
    try:
        cache_key = id(model)
        conv_model = _conv_submodel_cache.get(cache_key)
        base_model = model.get_layer("densenet121")
        if conv_model is None:
            conv_layer = base_model.get_layer("relu")
            conv_model = keras.Model(
                inputs=base_model.input,
                outputs=[conv_layer.output, base_model.output],
                name="densenet121_gradcam_extractor",
            )
            _conv_submodel_cache[cache_key] = conv_model

        rescale = model.get_layer("densenet_rescale")
        normalize = model.get_layer("densenet_normalize")
        gap = model.get_layer("global_avg_pool")
        drop1 = model.get_layer("head_dropout_1")
        dense_256 = model.get_layer("head_dense_256")
        drop2 = model.get_layer("head_dropout_2")
        head_out = model.get_layer("predictions")

        x_pre = normalize(rescale(tf.convert_to_tensor(batch_raw_float32, dtype=tf.float32)))

        with tf.GradientTape() as tape:
            conv_out, base_out = conv_model(x_pre, training=False)
            h = gap(base_out)
            h = drop1(h, training=False)
            h = dense_256(h)
            h = drop2(h, training=False)
            preds = head_out(h)
            pred_idx = int(tf.argmax(preds[0]).numpy())
            target_score = preds[:, pred_idx]

        probs = preds[0].numpy().astype(np.float64)
        grads = tape.gradient(target_score, conv_out)
        if grads is not None:
            weights = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)
            cam = tf.maximum(cam, 0.0)
            max_val = float(tf.reduce_max(cam).numpy())
            if max_val > 1e-8:
                cam_2d = (cam / max_val).numpy().astype(np.float32)
            else:
                cam_2d = np.zeros(cam.shape, dtype=np.float32)
            overlay = _build_overlay_image(orig_rgb_pil, cam_2d)
        else:
            overlay = None
        return probs, overlay
    except Exception as exc:
        print(f"WARNING: Grad-CAM generation unavailable ({exc}); falling back to standard prediction.")
        probs = model.predict(batch_raw_float32, verbose=0)[0].astype(np.float64)
        return probs, None


def generate_report_explanation(predicted_class, probs, class_labels, gradcam_available=True):
    """Build a clear, honest, structured educational report explanation."""
    order = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    top_idx, second_idx = order[0], order[1]
    top_pct = float(probs[top_idx]) * 100.0
    second_label = class_labels[second_idx]
    second_pct = float(probs[second_idx]) * 100.0
    margin = top_pct - second_pct

    if top_pct >= 85.0:
        conf_level = "high"
    elif top_pct >= 60.0:
        conf_level = "moderate"
    else:
        conf_level = "low (borderline)"

    class_descriptions = {
        "COVID": (
            "The model assigned the highest score to the COVID category. In chest radiograph "
            "datasets, COVID-19 patterns are often associated with bilateral or peripheral "
            "ground-glass opacities and patchy airspace changes, though these findings overlap "
            "substantially with other viral and inflammatory lung conditions."
        ),
        "NORMAL": (
            "The model assigned the highest score to the NORMAL category. Normal frontal chest "
            "radiographs generally demonstrate clear lung fields without prominent focal "
            "consolidation, diffuse opacities, or overt parenchymal abnormality."
        ),
        "PNEUMONIA": (
            "The model assigned the highest score to the PNEUMONIA category. Radiographs labeled "
            "as pneumonia typically exhibit localized or lobar consolidation, hazy opacities, or "
            "increased interstitial markings compared with normal lung fields."
        ),
    }

    lines = [
        f"Summary: The AI screening model classified this uploaded chest X-ray as {predicted_class} "
        f"with {conf_level} confidence ({top_pct:.2f}%). The next highest class was {second_label} "
        f"at {second_pct:.2f}% (confidence margin: {margin:.2f} percentage points).",
        "",
        f"Model Context: {class_descriptions.get(predicted_class, '')}",
    ]

    if margin < 20.0:
        lines += [
            "",
            "Uncertainty Note: The margin between the top two classes is narrow (<20 percentage "
            "points), indicating visual ambiguity. Treat this output with extra caution.",
        ]

    if gradcam_available:
        lines += [
            "",
            "Grad-CAM Interpretation: Warm colors (red/yellow) highlight the radiograph regions "
            "that contributed most strongly to the model's predicted score, while cool colors "
            "(blue) indicate lower contribution. Highlighted regions reflect model attention and "
            "do not constitute confirmed anatomical pathology.",
        ]
    else:
        lines += [
            "",
            "Grad-CAM Note: A Grad-CAM heatmap overlay was unavailable for this analysis.",
        ]

    lines += [
        "",
        "Clinical Caution: This automated summary is generated strictly for educational and "
        "research demonstration. It is NOT a medical diagnosis and cannot replace clinical "
        "assessment, laboratory testing, or review by a qualified radiologist or physician.",
    ]
    return "\n".join(lines)


def _rl_image_from_pil(pil_img, max_w, max_h):
    """Embed a PIL image cleanly into ReportLab preserving exact aspect ratio."""
    rgb = pil_img.convert("RGB").copy()
    rgb.thumbnail((640, 640), Image.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92, optimize=True)
    buf.seek(0)
    iw, ih = rgb.size
    scale = min(max_w / max(1, iw), max_h / max(1, ih))
    return RLImage(buf, width=iw * scale, height=ih * scale)


def _confidence_bar_drawing(prob, bar_color, width=215, height=9):
    d = Drawing(width, height)
    d.add(Rect(0, 0, width, height, rx=4, ry=4, fillColor=colors.HexColor("#E8EDF2"), strokeColor=None))
    fill_w = max(0.0, min(1.0, float(prob))) * width
    if fill_w > 0:
        d.add(Rect(0, 0, max(4.0, fill_w), height, rx=4, ry=4, fillColor=bar_color, strokeColor=None))
    return d


def render_report_pdf_bytes(report, original_pil=None, gradcam_pil=None):
    """Generate a clean, patient-friendly A4 PDF report using ReportLab.

    Contains ONLY the requested report fields:
      1. Unique Report ID
      2. Patient ID
      3. Patient name
      4. Prediction date and time
      5. Original uploaded X-ray image
      6. Predicted class
      7. COVID confidence score
      8. NORMAL confidence score
      9. PNEUMONIA confidence score
      10. Grad-CAM visualization
      11. AI-generated report explanation
    Plus a brief educational non-diagnosis disclaimer.
    Intentionally excludes model name/version and unnecessary technical details.
    """
    buf = io.BytesIO()
    margin = 16 * mm
    page_w, _ = A4
    content_w = page_w - 2 * margin

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=11 * mm,
        bottomMargin=11 * mm,
        title=f"Chest X-ray Report {report.get('report_code') or report.get('id', '')}",
    )

    navy = colors.HexColor("#1D4E89")
    ink = colors.HexColor("#182230")
    muted = colors.HexColor("#526071")
    border = colors.HexColor("#D8E0E8")
    surface = colors.HexColor("#F7F9FC")
    class_colors = {
        "COVID": colors.HexColor("#B42318"),
        "NORMAL": colors.HexColor("#067647"),
        "PNEUMONIA": colors.HexColor("#B54708"),
    }

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "RptTitle", parent=styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=19, leading=23, textColor=colors.white, spaceAfter=2,
    )
    s_hdr_right = ParagraphStyle(
        "RptHdrRight", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=10, leading=14, textColor=colors.white, alignment=2,
    )
    s_hdr_sub = ParagraphStyle(
        "RptHdrSub", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8.5, leading=12, textColor=colors.HexColor("#DCE8F5"), alignment=2,
    )
    s_section = ParagraphStyle(
        "RptSection", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=11.5, leading=15, textColor=ink, spaceBefore=2, spaceAfter=6,
    )
    s_label = ParagraphStyle(
        "RptLabel", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=7.5, leading=10, textColor=muted,
    )
    s_value = ParagraphStyle(
        "RptValue", parent=styles["Normal"],
        fontName="Helvetica", fontSize=10, leading=14, textColor=ink,
    )
    s_pred = ParagraphStyle(
        "RptPred", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=22, leading=26,
        textColor=class_colors.get(report["predicted_class"], navy),
    )
    s_caption = ParagraphStyle(
        "RptCaption", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=8.5, leading=12, textColor=muted, alignment=1,
    )
    s_body = ParagraphStyle(
        "RptBody", parent=styles["Normal"],
        fontName="Helvetica", fontSize=9.0, leading=12.4, textColor=colors.HexColor("#24303F"), spaceAfter=4,
    )
    s_exp_heading = ParagraphStyle(
        "RptExpHeading", parent=styles["Normal"],
        fontName="Helvetica-Bold", fontSize=9.3, leading=12.5, textColor=ink, spaceBefore=3, spaceAfter=1.5,
    )
    s_exp_bullet = ParagraphStyle(
        "RptExpBullet", parent=s_body,
        leftIndent=10, firstLineIndent=-6, spaceAfter=1.5,
    )
    s_disc = ParagraphStyle(
        "RptDisc", parent=styles["Normal"],
        fontName="Helvetica", fontSize=8, leading=11.5, textColor=colors.HexColor("#7A2E0E"),
    )

    report_code = escape(str(report.get("report_code") or f"RPT-{report.get('id', '')}"))
    created_at = escape(str(report.get("created_at") or ""))
    patient_id = escape(str(report.get("patient_code") or "Unassigned"))
    patient_name = escape(str(report.get("patient_name") or "Not provided"))
    pred_class = str(report["predicted_class"])

    story = []

    # 1. Header Banner
    hdr = Table(
        [[
            Paragraph("Chest X-ray Analysis Report", s_title),
            Paragraph(f"Report ID: {report_code}", s_hdr_right),
        ], [
            Paragraph("Screening Summary", ParagraphStyle("HdrTag", parent=s_hdr_sub, alignment=0)),
            Paragraph(f"Date &amp; Time: {created_at}", s_hdr_sub),
        ]],
        colWidths=[content_w * 0.58, content_w * 0.42],
    )
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), navy),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 14),
        ("RIGHTPADDING", (0, 0), (-1, -1), 14),
        ("TOPPADDING", (0, 0), (-1, 0), 14),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
        ("TOPPADDING", (0, 1), (-1, 1), 0),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 13),
    ]))
    story.append(hdr)
    story.append(Spacer(1, 8))

    # 2. Patient Information Card
    info = Table(
        [[
            Paragraph("REPORT ID", s_label),
            Paragraph("PATIENT ID", s_label),
            Paragraph("PATIENT NAME", s_label),
        ], [
            Paragraph(f"<b>{report_code}</b>", s_value),
            Paragraph(f"<b>{patient_id}</b>", s_value),
            Paragraph(f"<b>{patient_name}</b>", s_value),
        ]],
        colWidths=[content_w * 0.34, content_w * 0.28, content_w * 0.38],
    )
    info.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), surface),
        ("BOX", (0, 0), (-1, -1), 0.75, border),
        ("LINEBEFORE", (1, 0), (-1, -1), 0.5, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, 0), 8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
        ("TOPPADDING", (0, 1), (-1, 1), 1),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
    ]))
    story.append(info)
    story.append(Spacer(1, 8))

    # 3. Prediction Summary & 3-Class Confidence Scores
    bar_rows = []
    for label, prob in (
        ("COVID", float(report["covid_prob"])),
        ("NORMAL", float(report["normal_prob"])),
        ("PNEUMONIA", float(report["pneumonia_prob"])),
    ):
        pct = f"{prob * 100.0:.2f}%"
        weight_tag = "b" if label == pred_class else "font"
        bar_rows.append([
            Paragraph(f"<{weight_tag}>{label}</{weight_tag}>", s_value),
            _confidence_bar_drawing(prob, class_colors[label], width=170, height=8.5),
            Paragraph(f"<b>{pct}</b>", ParagraphStyle("Pct", parent=s_value, alignment=2)),
        ])

    bars_tbl = Table(bar_rows, colWidths=[72, 182, 54])
    bars_tbl.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))

    pred_tbl = Table(
        [[
            [
                Paragraph("PREDICTED CLASS", s_label),
                Spacer(1, 4),
                Paragraph(escape(pred_class), s_pred),
                Spacer(1, 4),
                Paragraph(f"Highest Confidence: <b>{float(report['top_confidence']) * 100.0:.2f}%</b>", s_value),
            ],
            bars_tbl,
        ]],
        colWidths=[content_w * 0.36, content_w * 0.64],
    )
    pred_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.75, border),
        ("LINEBEFORE", (1, 0), (1, 0), 0.5, border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 12),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 12),
    ]))
    story.append(pred_tbl)
    story.append(Spacer(1, 9))

    # 4. Side-by-Side Original X-ray & Grad-CAM Visualization
    story.append(Paragraph("Chest X-ray &amp; Grad-CAM Visualization", s_section))
    cell_w = (content_w - 10) / 2.0
    img_max_w = cell_w - 14
    img_max_h = 172

    orig_cell = (
        _rl_image_from_pil(original_pil, img_max_w, img_max_h)
        if original_pil is not None
        else Paragraph("Original X-ray image not available.", s_caption)
    )
    cam_cell = (
        _rl_image_from_pil(gradcam_pil, img_max_w, img_max_h)
        if gradcam_pil is not None
        else Paragraph("Grad-CAM visualization not available.", s_caption)
    )

    imgs_tbl = Table(
        [
            [orig_cell, "", cam_cell],
            [Paragraph("Original Uploaded X-ray", s_caption), "", Paragraph("Grad-CAM Visualization", s_caption)],
        ],
        colWidths=[cell_w, 10, cell_w],
    )
    imgs_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#0F172A")),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#0F172A")),
        ("BOX", (0, 0), (0, 0), 0.75, border),
        ("BOX", (2, 0), (2, 0), 0.75, border),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, 0), 6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
        ("LEFTPADDING", (0, 0), (-1, 0), 6),
        ("RIGHTPADDING", (0, 0), (-1, 0), 6),
        ("TOPPADDING", (0, 1), (-1, 1), 5),
        ("BOTTOMPADDING", (0, 1), (-1, 1), 2),
    ]))
    story.append(imgs_tbl)
    story.append(Spacer(1, 9))

    # 5. AI-Generated Report Explanation
    story.append(Paragraph("Report Explanation", s_section))
    from text_formatting import render_pdf_explanation_flowables
    raw_exp = (report.get("explanation") or "").strip()
    exp_paras = render_pdf_explanation_flowables(raw_exp, s_body, s_exp_heading, s_exp_bullet)

    exp_tbl = Table([[exp_paras]], colWidths=[content_w])
    exp_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), surface),
        ("BOX", (0, 0), (-1, -1), 0.75, border),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(exp_tbl)
    story.append(Spacer(1, 8))

    # 6. Educational Disclaimer
    disc_tbl = Table(
        [[Paragraph(
            "<b>Educational &amp; Research Disclaimer:</b> This report is generated strictly "
            "for educational and research purposes and is <b>not</b> a medical diagnosis. "
            "It must not be used to prescribe treatment or replace evaluation by a qualified "
            "doctor or radiologist.",
            s_disc,
        )]],
        colWidths=[content_w],
    )
    disc_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFFAEB")),
        ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#FEDF89")),
        ("LEFTPADDING", (0, 0), (-1, -1), 11),
        ("RIGHTPADDING", (0, 0), (-1, -1), 11),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(disc_tbl)

    doc.build(story)
    return buf.getvalue()
