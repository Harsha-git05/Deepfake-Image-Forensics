
import os
import io
import uuid
import hashlib
import shutil
import subprocess
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from transformers import pipeline
from simple_lama_inpainting import SimpleLama

from sqlalchemy import (
    create_engine, Column, Integer, String,
    Float, DateTime
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parent

UPLOAD_DIR = BASE / "uploads"
ORIGINAL_DIR = UPLOAD_DIR / "originals"
HEATMAP_DIR = UPLOAD_DIR / "heatmaps"
RECON_DIR = UPLOAD_DIR / "reconstructed"
REPORT_DIR = BASE / "reports"

for folder in [
    ORIGINAL_DIR, HEATMAP_DIR, RECON_DIR, REPORT_DIR
]:
    folder.mkdir(parents=True, exist_ok=True)

MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_IMAGE_DIMENSION = 6000

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

AI_MODEL_NAME = "Smogy/SMOGY-Ai-images-detector"

CATNET_DIR = Path(
    os.getenv("CATNET_DIR", str(BASE / "CAT-Net"))
).resolve()

CATNET_PYTHON = os.getenv(
    "CATNET_PYTHON", "python"
)

# This must be the actual output directory configured
# in the official CAT-Net project.
CATNET_OUTPUT_DIR = Path(
    os.getenv(
        "CATNET_OUTPUT_DIR",
        str(CATNET_DIR / "output_pred")
    )
).resolve()


# --------------------------------------------------
# 2. DATABASE
# --------------------------------------------------

DATABASE_URL = "sqlite:///./forensic.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255))
    sha256_hash = Column(String(64))
    verdict = Column(String(100))

    ai_probability = Column(Float)
    real_probability = Column(Float)

    manipulation_status = Column(String(100))
    suspicious_area = Column(Float)

    original_path = Column(String(500))
    heatmap_path = Column(String(500))
    reconstructed_path = Column(String(500))

    reconstruction_status = Column(String(255))
    timestamp = Column(DateTime, default=datetime.utcnow)


Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# --------------------------------------------------
# 3. FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="Deepfake Image Forensics",
    description="AI image detection and manipulation analysis",
    version="1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5500",
                   "http://127.0.0.1:5500"],
    allow_methods=["*"],
    allow_headers=["*"]
)

app.mount(
    "/uploads",
    StaticFiles(directory=str(UPLOAD_DIR)),
    name="uploads"
)


# --------------------------------------------------
# 4. LAZY MODEL LOADING
# --------------------------------------------------

ai_detector = None
lama_model = None


def get_ai_detector():
    global ai_detector

    if ai_detector is None:
        device = 0 if torch.cuda.is_available() else -1

        ai_detector = pipeline(
            "image-classification",
            model=AI_MODEL_NAME,
            device=device
        )

    return ai_detector


def get_lama():
    global lama_model

    if lama_model is None:
        lama_model = SimpleLama()

    return lama_model


# --------------------------------------------------
# 5. AI-GENERATED IMAGE DETECTION
# --------------------------------------------------

def detect_ai_image(image):

    detector = get_ai_detector()
    predictions = detector(image)

    ai_score = 0.0
    real_score = 0.0

    for item in predictions:
        label = item["label"].lower()
        score = float(item["score"])

        if any(word in label for word in [
            "fake", "artificial", "ai-generated",
            "synthetic", "generated"
        ]):
            ai_score += score

        elif any(word in label for word in [
            "real", "human", "authentic", "natural"
        ]):
            real_score += score

    # Do not guess if the model's labels are unfamiliar.
    if ai_score + real_score == 0:
        return {
            "verdict": "Inconclusive",
            "ai_probability": None,
            "real_probability": None,
            "raw_predictions": predictions
        }

    total = ai_score + real_score
    ai_score /= total
    real_score /= total

    if ai_score >= 0.80:
        verdict = "Likely AI-generated"
    elif real_score >= 0.80:
        verdict = "Likely real"
    else:
        verdict = "Inconclusive"

    return {
        "verdict": verdict,
        "ai_probability": round(ai_score * 100, 2),
        "real_probability": round(real_score * 100, 2),
        "raw_predictions": predictions
    }


# --------------------------------------------------
# 6. CAT-NET MANIPULATION LOCALIZATION
# --------------------------------------------------

def run_catnet(image_path, image_id):

    if not CATNET_DIR.exists():
        return None, "CAT-Net repository not found"

    if not CATNET_OUTPUT_DIR.exists():
        CATNET_OUTPUT_DIR.mkdir(
            parents=True, exist_ok=True
        )

    input_dir = CATNET_DIR / "input"
    input_dir.mkdir(exist_ok=True)

    # Use a unique filename for each request.
    catnet_input = input_dir / f"{image_id}.jpg"

    with Image.open(image_path) as im:
        im.convert("RGB").save(
            catnet_input, format="JPEG", quality=95
        )

    try:
        # Official CAT-Net inference script.
        # Configure its input and output paths as explained
        # in the setup instructions.
        subprocess.run(
            [CATNET_PYTHON, "tools/infer.py"],
            cwd=str(CATNET_DIR),
            check=True,
            timeout=600,
            capture_output=True,
            text=True
        )

        # Expected raw mask filename.
        mask_path = (
            CATNET_OUTPUT_DIR / f"{image_id}_mask.png"
        )

        if not mask_path.exists():
            return None, (
                "CAT-Net ran, but its raw mask was not found. "
                "Configure the inference script to save "
                f"{image_id}_mask.png"
            )

        mask = Image.open(mask_path).convert("L")

        with Image.open(image_path) as original:
            mask = mask.resize(
                original.size,
                Image.Resampling.NEAREST
            )

        return mask, "CAT-Net mask generated"

    except subprocess.TimeoutExpired:
        return None, "CAT-Net inference timed out"

    except subprocess.CalledProcessError as error:
        return None, (
            "CAT-Net inference failed: "
            + (error.stderr or str(error))[-1000:]
        )


# --------------------------------------------------
# 7. HEATMAP GENERATION
# --------------------------------------------------

def create_heatmap(original_image, mask, output_path):

    original = original_image.convert("RGB")
    mask = mask.convert("L")

    mask_array = np.array(mask)

    overlay = np.zeros(
        (mask_array.shape[0], mask_array.shape[1], 3),
        dtype=np.uint8
    )

    overlay[:, :, 0] = 255

    alpha = (
        mask_array.astype(np.float32) / 255.0
    ) * 0.55

    original_array = np.array(original).astype(np.float32)

    result = (
        original_array * (1 - alpha[..., None])
        + overlay.astype(np.float32) * alpha[..., None]
    )

    result = np.clip(result, 0, 255).astype(np.uint8)

    Image.fromarray(result).save(output_path)


# --------------------------------------------------
# 8. LAMA RECONSTRUCTION
# --------------------------------------------------

def reconstruct_image(original_image, mask, output_path):

    lama = get_lama()

    result = lama(
        original_image.convert("RGB"),
        mask.convert("L")
    )

    result.convert("RGB").save(output_path)


# --------------------------------------------------
# 9. PDF REPORT
# --------------------------------------------------

def generate_report(record):

    report_path = REPORT_DIR / f"{record.id}.pdf"

    pdf = canvas.Canvas(
        str(report_path),
        pagesize=A4
    )

    width, height = A4

    y = height - 55

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(45, y, "DEEPFAKE IMAGE FORENSICS REPORT")

    y -= 40

    pdf.setFont("Helvetica", 10)

    details = [
        f"Report ID: {record.id}",
        f"Filename: {record.filename}",
        f"Date: {record.timestamp}",
        f"SHA-256: {record.sha256_hash}",
        f"AI verdict: {record.verdict}",
        f"AI probability: {record.ai_probability}",
        f"Real probability: {record.real_probability}",
        f"Manipulation status: {record.manipulation_status}",
        f"Suspicious area (%): {record.suspicious_area}",
        f"Reconstruction: {record.reconstruction_status}"
    ]

    for line in details:
        pdf.drawString(45, y, line[:110])
        y -= 22

        if y < 100:
            pdf.showPage()
            y = height - 55
            pdf.setFont("Helvetica", 10)

    y -= 10
    pdf.setFont("Helvetica-Bold", 11)
    pdf.drawString(45, y, "Important limitations")

    y -= 22
    pdf.setFont("Helvetica", 9)

    notes = [
        "AI detection scores are model outputs, not proof of authenticity.",
        "CAT-Net only detects manipulation patterns it can recognize.",
        "A reconstruction is AI-generated and is not the verified original.",
        "SHA-256 identifies file changes after hashing; it does not",
        "prove that the uploaded image was genuine before analysis."
    ]

    for line in notes:
        pdf.drawString(45, y, line)
        y -= 17

    pdf.save()

    return report_path


# --------------------------------------------------
# 10. IMAGE ANALYSIS ENDPOINT
# --------------------------------------------------

@app.post("/analyze")
async def analyze_image(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):

    if not file.filename:
        raise HTTPException(400, "Filename is missing")

    contents = await file.read(MAX_FILE_SIZE + 1)

    if not contents:
        raise HTTPException(400, "Empty image")

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            413,
            "Maximum upload size is 20 MB"
        )

    # Verify image format before processing.
    try:
        with Image.open(io.BytesIO(contents)) as check:
            image_format = check.format

            if image_format not in ALLOWED_FORMATS:
                raise HTTPException(
                    400,
                    "Only JPG, PNG and WEBP are supported"
                )

            check.verify()

        with Image.open(io.BytesIO(contents)) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "Invalid image file")

    width, height = image.size

    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise HTTPException(
            400,
            "Image dimensions must not exceed 6000 x 6000"
        )

    image_id = str(uuid.uuid4())

    # SHA-256 of the exact uploaded bytes.
    sha256_hash = hashlib.sha256(contents).hexdigest()

    # Preserve the original uploaded bytes unchanged.
    extension = {
        "JPEG": ".jpg",
        "PNG": ".png",
        "WEBP": ".webp"
    }[image_format]

    original_path = ORIGINAL_DIR / (
        image_id + extension
    )

    original_path.write_bytes(contents)

    # AI classification.
    try:
        ai_result = detect_ai_image(image)
    except Exception as error:
        raise HTTPException(
            503,
            f"AI detection model failed: {str(error)[:300]}"
        )

    # CAT-Net localization.
    mask, catnet_status = run_catnet(
        original_path, image_id
    )

    heatmap_path = None
    reconstructed_path = None

    suspicious_area = 0.0
    manipulation_status = "Localization unavailable"

    reconstruction_status = (
        "Not performed: no valid CAT-Net mask"
    )

    if mask is not None:

        mask_array = np.array(mask)

        # Ignore very weak values; retain strong mask pixels.
        binary_mask = (mask_array >= 128).astype(np.uint8) * 255

        mask = Image.fromarray(binary_mask)

        suspicious_pixels = np.count_nonzero(binary_mask)

        total_pixels = binary_mask.size

        suspicious_area = (
            suspicious_pixels / total_pixels
        ) * 100

        if suspicious_area > 0:
            manipulation_status = "Suspicious region identified"
        else:
            manipulation_status = (
                "No suspicious region identified by CAT-Net"
            )

        heatmap_path = HEATMAP_DIR / f"{image_id}.jpg"

        create_heatmap(
            image,
            mask,
            heatmap_path
        )

        if suspicious_area > 0:
            reconstructed_path = (
                RECON_DIR / f"{image_id}.jpg"
            )

            try:
                reconstruct_image(
                    image,
                    mask,
                    reconstructed_path
                )

                reconstruction_status = (
                    "AI-estimated reconstruction generated"
                )

            except Exception as error:
                reconstructed_path = None
                reconstruction_status = (
                    "LaMa failed: " + str(error)[:250]
                )

        else:
            reconstruction_status = (
                "Not performed: no mask pixels above threshold"
            )

    # Store analysis in database.
    record = AnalysisResult(
        filename=Path(file.filename).name,
        sha256_hash=sha256_hash,
        verdict=ai_result["verdict"],
        ai_probability=ai_result["ai_probability"],
        real_probability=ai_result["real_probability"],
        manipulation_status=manipulation_status,
        suspicious_area=round(suspicious_area, 2),
        original_path=str(original_path.relative_to(BASE)),
        heatmap_path=(
            str(heatmap_path.relative_to(BASE))
            if heatmap_path else None
        ),
        reconstructed_path=(
            str(reconstructed_path.relative_to(BASE))
            if reconstructed_path else None
        ),
        reconstruction_status=reconstruction_status
    )

    db.add(record)
    db.commit()
    db.refresh(record)

    return {
        "analysis_id": record.id,
        "filename": record.filename,
        "sha256": sha256_hash,

        "ai_detection": ai_result,

        "manipulation_detection": {
            "status": manipulation_status,
            "catnet_status": catnet_status,
            "suspicious_area_percent": round(
                suspicious_area, 2
            )
        },

        "reconstruction": {
            "status": reconstruction_status
        },

        "images": {
            "original": (
                "/uploads/" +
                str(original_path.relative_to(UPLOAD_DIR))
            ),
            "heatmap": (
                "/uploads/" +
                str(heatmap_path.relative_to(UPLOAD_DIR))
                if heatmap_path else None
            ),
            "reconstructed": (
                "/uploads/" +
                str(reconstructed_path.relative_to(UPLOAD_DIR))
                if reconstructed_path else None
            )
        }
    }


# --------------------------------------------------
# 11. ANALYSIS HISTORY
# --------------------------------------------------

@app.get("/history")
def get_history(db: Session = Depends(get_db)):

    records = (
        db.query(AnalysisResult)
        .order_by(AnalysisResult.id.desc())
        .limit(100)
        .all()
    )

    return [
        {
            "id": r.id,
            "filename": r.filename,
            "verdict": r.verdict,
            "ai_probability": r.ai_probability,
            "manipulation_status": r.manipulation_status,
            "timestamp": r.timestamp
        }
        for r in records
    ]


@app.get("/history/{result_id}")
def get_result(
    result_id: int,
    db: Session = Depends(get_db)
):

    record = db.query(AnalysisResult).filter(
        AnalysisResult.id == result_id
    ).first()

    if record is None:
        raise HTTPException(404, "Analysis not found")

    return {
        "id": record.id,
        "filename": record.filename,
        "verdict": record.verdict,
        "ai_probability": record.ai_probability,
        "real_probability": record.real_probability,
        "manipulation_status": record.manipulation_status,
        "suspicious_area": record.suspicious_area,
        "reconstruction_status": record.reconstruction_status,
        "sha256": record.sha256_hash
    }


# --------------------------------------------------
# 12. DOWNLOAD PDF REPORT
# --------------------------------------------------

@app.get("/report/{result_id}")
def download_report(
    result_id: int,
    db: Session = Depends(get_db)
):

    from fastapi.responses import FileResponse

    record = db.query(AnalysisResult).filter(
        AnalysisResult.id == result_id
    ).first()

    if record is None:
        raise HTTPException(404, "Analysis not found")

    report_path = generate_report(record)

    return FileResponse(
        str(report_path),
        media_type="application/pdf",
        filename=f"forensic_report_{result_id}.pdf"
    )


# --------------------------------------------------
# 13. HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Deepfake Image Forensics API is running",
        "docs": "/docs"
    }
