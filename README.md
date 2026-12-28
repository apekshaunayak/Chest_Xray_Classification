# Chest X-Ray Analysis and Disease Classification Using Deep Learning

An academic Flask web application for three-class frontal chest radiograph screening (**COVID**, **NORMAL**, and **PNEUMONIA**) with genuine Grad-CAM visualizations, plain-language multilingual AI explanations, an educational AI chatbot, role-based portals (Patient, Doctor, Admin), downloadable PDF reports, and support query management.

---

## Project Overview

This system combines transfer-learning deep neural networks (DenseNet121 as the primary inference model, with MobileNetV2 retained for comparison) with a role-based healthcare portal:

- **Input:** Frontal chest X-ray images (`JPG`, `JPEG`, `PNG`), converted to 3-channel RGB and resized to `224 × 224`.
- **Classes:** `COVID` (0), `NORMAL` (1), `PNEUMONIA` (2).
- **Explainability:** Genuine gradient-weighted class activation mapping (**Grad-CAM**) overlaid on the uploaded radiograph.
- **Plain-language reporting:** Optional Gemini-powered report explanations with on-demand translation into **English**, **Kannada**, **Hindi**, **Telugu**, and **Malayalam** (original English explanation is preserved unchanged).

---

## Features

- **Role-Based Authentication & Access Control:**
  - **Patient:** Registration with unique manual Patient ID, Gmail SMTP email OTP verification, and `phonenumbers` format validation; personal dashboard, X-ray upload, prediction history, saved PDF reports, AI assistant, and support requests.
  - **Doctor:** Registration requiring email OTP verification, phone format validation, qualification, and medical registration number; accounts start in `PENDING` status until approved by an Admin. Approved doctors can look up patients by Patient ID, view/download shared reports, upload X-rays linked to a patient account, and use the AI assistant.
  - **Admin:** Bootstrapped exclusively via environment variables (no public admin registration). Reviews/approves/rejects doctor registrations, manages user account status, and responds to public and patient support queries.
- **Permanent Report Storage & PDF Export:** SQLite metadata + local private image storage outside `static/`, with downloadable ReportLab PDF reports (English). Opening or downloading an existing report never reruns the model.
- **AI Report Explainer & Chatbot:** Configurable external LLM integration (Gemini SDK or OpenAI-compatible endpoint). Only minimal, non-identifying prediction outputs are sent externally — patient names, Patient IDs, contact details, and X-ray images are never sent.
- **Contact & Support Query Inbox:** Public `/contact` form and authenticated patient support form with SMTP admin email notifications and reply tracking.

---

## System Architecture

```text
Browser (Patient / Doctor / Admin / Visitor)
        │
        ▼
Flask Web Application (app.py)
  ├── auth.py              # Password hashing, CSRF, role decorators, input validation
  ├── verification.py      # Email OTP (SMTP) + phone validation + support email delivery
  ├── db.py                # SQLite schema & connection management (instance/app.db)
  ├── report_utils.py      # ReportLab PDF generation
  ├── text_formatting.py   # Safe allowlisted Markdown-to-HTML / PDF formatting
  ├── llm_explainer.py     # Privacy-minimal AI Report Explainer & multilingual translation
  ├── chatbot.py           # Context-aware educational AI assistant
  ├── models/              # Trained Keras models (DenseNet121 & MobileNetV2)
  ├── templates/           # Jinja2 HTML views
  └── static/              # Stylesheet (style.css) and UI assets (images/hero-doctor.jpg)
```

---

## Model Summary

| Model | File | Input | Validation Accuracy | Test Accuracy |
| --- | --- | --- | --- | --- |
| **DenseNet121** (primary) | `models/best_densenet121_model.keras` | 224×224 RGB | 97.04% | 97.24%* |
| **MobileNetV2** (comparison) | `models/best_mobilenetv2_model.keras` | 224×224 RGB | 94.18% | 92.31% |

*\*Disclosures:*
- *The test split used for DenseNet121 evaluation had already been evaluated during MobileNetV2 development, so it does not represent a strictly untouched final hold-out evaluation.*
- *NORMAL and PNEUMONIA images are grouped by Patient ID across splits; COVID patient IDs were unavailable in the source dataset, so COVID images were grouped by perceptual similarity only.*
- *Both models embed their preprocessing layers directly (`Rescaling` / `Normalization`). Raw `[0, 255]` RGB values are passed during inference.*

---

## Technologies Used

- **Backend:** Python, Flask, Werkzeug, SQLite
- **Deep Learning & Imaging:** TensorFlow, Keras, NumPy, Pillow, ImageHash
- **AI Integration:** Google Gen AI SDK (`google-genai`) / OpenAI-compatible HTTP API
- **Reporting & Validation:** ReportLab, `phonenumbers`, `email-validator`, `python-dotenv`
- **Frontend:** HTML5, CSS3, Jinja2 templates, vanilla JavaScript

---

## Project Structure

```text
Final_Project/
├── app.py                   # Main Flask application, inference, Grad-CAM, routes
├── auth.py                  # Auth helpers, CSRF protection, validation
├── chatbot.py               # AI Educational Assistant integration
├── db.py                    # SQLite schema initialization & DB helpers
├── llm_explainer.py         # AI Report Explainer & multilingual translation
├── report_utils.py          # PDF report generation (ReportLab)
├── text_formatting.py       # Safe Markdown rendering & normalization
├── verification.py          # Email OTP & support notification SMTP utilities
├── requirements.txt         # Pinned Python dependencies
├── models/
│   ├── best_densenet121_model.keras
│   └── best_mobilenetv2_model.keras
├── src/                     # Dataset auditing, splitting, and model training scripts
├── templates/               # Jinja2 HTML templates
└── static/                  # CSS and static images
```

*(Private and generated directories — `.env`, `instance/`, `dataset/`, `cleaned_dataset/`, `results/`, `.venv/` — are intentionally excluded via `.gitignore`.)*

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/apekshaunayak/Chest_Xray_Classification.git
   cd Chest_Xray_Classification
   ```

2. **Create and activate a virtual environment:**
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Create a `.env` file in the project root** (never commit this file) and configure the environment variables you need:

   ```dotenv
   # Flask session secret (generate a strong random string)
   FLASK_SECRET_KEY=

   # Initial Admin bootstrap (no public admin registration)
   INITIAL_ADMIN_EMAIL=
   INITIAL_ADMIN_PASSWORD=
   INITIAL_ADMIN_NAME=System Admin
   INITIAL_ADMIN_CONTACT=

   # AI Report Explainer, Translation & Chatbot
   AI_PROVIDER=gemini
   AI_API_KEY=
   AI_MODEL=
   AI_API_BASE_URL=
   AI_TIMEOUT_SECONDS=25

   # Gmail SMTP for Email OTP & Support Query notifications
   SMTP_HOST=smtp.gmail.com
   SMTP_PORT=587
   SMTP_USE_TLS=true
   SMTP_USE_SSL=false
   SMTP_USERNAME=
   SMTP_PASSWORD=
   SMTP_FROM_EMAIL=
   SMTP_FROM_NAME=Chest X-ray Analysis Portal
   ADMIN_SUPPORT_EMAIL=
   ```

---

## Running the Application

```bash
python app.py
```

By default, open the local URL printed by Flask in your browser (the SQLite database under `instance/app.db` is initialized automatically on startup).

---

## Disclaimer

This project is developed solely for **academic demonstration and research**. Predictions, confidence scores, Grad-CAM visualizations, and AI-generated explanations are **not** confirmed medical diagnoses and must not replace evaluation, diagnosis, or treatment by a qualified radiologist or physician.
