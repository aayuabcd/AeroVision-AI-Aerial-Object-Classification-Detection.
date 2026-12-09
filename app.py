
from pathlib import Path
import json
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch

from PIL import Image
from torchvision import transforms


st.set_page_config(
    page_title="AeroVision AI | Intelligence Platform",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "bird_drone_cnn.pth"
YOLO_PATH = BASE_DIR / "models" / "best.pt"
DATA_PATH = BASE_DIR / "datasets" / "classification"
REPORT_PATH = BASE_DIR / "reports"

BG = "rgb(8, 13, 25)"
PANEL = "rgb(17, 29, 49)"
PANEL_LIGHT = "rgb(24, 41, 66)"
CYAN = "rgb(52, 211, 245)"
VIOLET = "rgb(155, 125, 255)"
WHITE = "rgb(239, 246, 255)"
MUTED = "rgb(164, 184, 210)"
BORDER = "rgb(46, 72, 105)"


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: dark;
    --bg: #080F1E;
    --surface: #111D33;
    --surface-2: #172843;
    --surface-3: #1C3150;
    --blue: #60A5FA;
    --body: #AFC4DF;
    --cyan: #22D3EE;
    --lavender: #A78BFA;
    --border: rgba(96, 165, 250, .22);
}

html, body, .stApp {
    background: var(--bg) !important;
    color: var(--body) !important;
    font-family: 'Inter', sans-serif !important;
}

.stApp {
    background-image:
        radial-gradient(ellipse at 12% 0%, rgba(34,211,238,.09), transparent 34%),
        radial-gradient(ellipse at 90% 12%, rgba(167,139,250,.10), transparent 32%) !important;
}

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"],
[data-testid="stVerticalBlock"],
[data-testid="stHorizontalBlock"] {
    background: transparent !important;
    color: var(--body) !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background: rgba(8,15,30,.92) !important;
}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div {
    background: linear-gradient(180deg, #0D1B31 0%, #0A1426 100%) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--body) !important;
}

h1, h2, h3, h4, h5, h6 {
    color: var(--blue) !important;
    font-weight: 750 !important;
    letter-spacing: -.35px;
}

p, span, label, li, small, .stMarkdown,
.stMarkdown p, .stCaption,
[data-testid="stWidgetLabel"] *,
[data-testid="stFileUploaderDropzoneInstructions"] * {
    color: var(--body) !important;
}

[data-testid="stCaptionContainer"] p {
    color: #8FAACB !important;
}

.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        118deg,
        rgba(20,54,91,.96),
        rgba(27,35,76,.96) 58%,
        rgba(19,48,71,.96)
    );
    border: 1px solid rgba(96,165,250,.42);
    border-radius: 24px;
    padding: 40px 42px;
    margin: 4px 0 27px;
    box-shadow: 0 18px 55px rgba(0,0,0,.25);
    animation: riseIn .75s ease both;
}

.hero:after {
    content: "";
    position: absolute;
    width: 260px;
    height: 260px;
    right: -75px;
    top: -120px;
    border: 1px solid rgba(34,211,238,.22);
    border-radius: 50%;
    box-shadow:
        0 0 0 28px rgba(34,211,238,.035),
        0 0 0 58px rgba(167,139,250,.025);
    pointer-events: none;
}

.hero h1 {
    color: var(--blue) !important;
    font-size: clamp(32px, 4vw, 46px);
    font-weight: 800;
    letter-spacing: -1.4px;
}

.hero p {
    color: #B8CDE6 !important;
    font-size: 15px;
    line-height: 1.85;
    max-width: 760px;
}

.eyebrow, .section-tag {
    color: var(--cyan) !important;
    font-size: 11px;
    letter-spacing: 2.8px;
    font-weight: 800;
    text-transform: uppercase;
}

.glow-line {
    height: 2px;
    background: linear-gradient(
        90deg,
        var(--cyan),
        var(--lavender),
        transparent
    );
    margin: 16px 0 23px;
    border-radius: 4px;
}

.panel, .metric {
    background: linear-gradient(
        145deg,
        rgba(28,49,80,.96),
        rgba(15,29,50,.98)
    );
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 13px;
    box-shadow: 0 8px 24px rgba(0,0,0,.13);
    transition:
        transform .28s ease,
        border-color .28s ease,
        box-shadow .28s ease;
    animation: riseIn .55s ease both;
}

.panel {
    min-height: 145px;
}

.metric {
    min-height: 105px;
    padding: 20px;
}

.panel:hover, .metric:hover {
    transform: translateY(-5px);
    border-color: rgba(34,211,238,.72);
    box-shadow:
        0 14px 34px rgba(10,160,210,.13),
        0 0 0 1px rgba(34,211,238,.08);
}

.panel h3 {
    color: var(--blue) !important;
    font-size: 18px;
}

.panel p {
    color: var(--body) !important;
    font-size: 13px;
    line-height: 1.75;
}

.metric-label {
    color: #8FAACB !important;
    font-size: 11px;
    letter-spacing: 1.1px;
    font-weight: 750;
}

.metric-value {
    color: var(--cyan) !important;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

[data-testid="stAlert"],
.stAlert,
div[role="alert"] {
    background: #142844 !important;
    color: var(--body) !important;
    border: 1px solid rgba(96,165,250,.35) !important;
    border-radius: 13px !important;
}

[data-testid="stAlert"] *,
.stAlert *,
div[role="alert"] * {
    color: var(--body) !important;
}

[data-testid="stFileUploader"],
[data-testid="stFileUploader"] section,
[data-testid="stFileUploaderDropzone"] {
    background: #111F36 !important;
    border: 1px dashed rgba(34,211,238,.58) !important;
    border-radius: 15px !important;
    color: var(--body) !important;
}

[data-testid="stFileUploader"] *,
[data-testid="stFileUploaderDropzone"] * {
    color: var(--body) !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(100deg, #1D7195, #4F559D) !important;
    color: #071426 !important;
    border: 1px solid var(--cyan) !important;
    border-radius: 9px !important;
}

[data-testid="stFileUploaderFile"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stFileUploaderFile"] * {
    color: var(--body) !important;
}

.stButton button,
.stDownloadButton button {
    background: linear-gradient(
        105deg,
        #22D3EE,
        #60A5FA 58%,
        #A78BFA
    ) !important;
    color: #081426 !important;
    border: 0 !important;
    border-radius: 11px !important;
    font-weight: 800 !important;
    padding: 9px 20px !important;
    box-shadow: 0 5px 18px rgba(34,211,238,.16);
    transition:
        transform .2s ease,
        box-shadow .2s ease,
        filter .2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    transform: translateY(-2px);
    filter: brightness(1.08);
    box-shadow: 0 9px 25px rgba(34,211,238,.28) !important;
}

input, textarea,
[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] > div {
    background: #111F36 !important;
    color: var(--body) !important;
    border-color: rgba(96,165,250,.35) !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="list"] {
    background: #111F36 !important;
}

[data-baseweb="menu"] *,
[data-baseweb="list"] * {
    color: var(--body) !important;
}

[data-testid="stExpander"] {
    background: #111F36 !important;
    border: 1px solid var(--border) !important;
    border-radius: 13px !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary * {
    color: var(--blue) !important;
}

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    background: #111F36 !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stDataFrame"] *,
[data-testid="stTable"] * {
    color: var(--body) !important;
}

[data-testid="stMetric"] {
    background: #111F36 !important;
    border: 1px solid var(--border) !important;
    border-radius: 13px !important;
    padding: 13px !important;
}

[data-testid="stMetric"] label,
[data-testid="stMetric"] [data-testid="stMetricLabel"] {
    color: #8FAACB !important;
}

[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: var(--cyan) !important;
}

[data-testid="stImage"] img {
    border-radius: 15px;
    border: 1px solid var(--border);
    box-shadow: 0 10px 26px rgba(0,0,0,.2);
}

[data-testid="stProgress"] > div {
    background: #203653 !important;
}

[data-testid="stProgress"] > div > div {
    background: linear-gradient(
        90deg,
        var(--cyan),
        var(--lavender)
    ) !important;
}

[data-testid="stRadio"] label,
[data-testid="stCheckbox"] label {
    color: var(--body) !important;
}

hr {
    border-color: rgba(96,165,250,.2) !important;
}

footer {
    visibility: hidden;
}

@keyframes riseIn {
    from {
        opacity: 0;
        transform: translateY(12px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@media (prefers-reduced-motion: reduce) {
    *, *:before, *:after {
        animation: none !important;
        transition: none !important;
    }
}

@media (max-width: 700px) {
    .hero {
        padding: 26px 22px;
    }

    .hero h1 {
        font-size: 31px;
    }
}
</style>
""", unsafe_allow_html=True)


def dark_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgb(17, 29, 49)",
        plot_bgcolor="rgb(17, 29, 49)",
        font=dict(color="#AFC4DF", family="Inter"),
        title_font=dict(color="#60A5FA"),
        legend=dict(
            font=dict(color="#AFC4DF"),
            bgcolor="rgba(0,0,0,0)"
        ),
        margin=dict(l=25, r=25, t=65, b=35),
        xaxis=dict(
            gridcolor="rgb(42, 60, 85)",
            zerolinecolor="rgb(42, 60, 85)",
            color="#AFC4DF"
        ),
        yaxis=dict(
            gridcolor="rgb(42, 60, 85)",
            zerolinecolor="rgb(42, 60, 85)",
            color="#AFC4DF"
        )
    )
    return fig


def get_dataset_counts():
    counts = {}

    for split in ["train", "val", "test"]:
        for label in ["Bird", "Drone"]:
            folder = DATA_PATH / split / label

            if folder.exists():
                count = sum(
                    1 for file in folder.iterdir()
                    if file.suffix.lower() in [
                        ".jpg", ".jpeg", ".png", ".webp"
                    ]
                )
            else:
                count = 0

            counts[f"{split}_{label}"] = count

    return counts

@st.cache_resource
def load_classifier():
    if not MODEL_PATH.exists():
        return None, None

    try:
        from aerovision.model import BirdDroneCNN

        checkpoint = torch.load(
            MODEL_PATH,
            map_location="cpu",
            weights_only=False
        )

        classes = checkpoint.get("classes", ["Bird", "Drone"])
        image_size = checkpoint.get("image_size", 224)

        model = BirdDroneCNN(num_classes=len(classes))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        return model, {
            "classes": classes,
            "image_size": image_size
        }

    except Exception as error:
        st.error(f"Classifier loading failed: {error}")
        return None, None


@st.cache_resource
def load_detector():
    if not YOLO_PATH.exists():
        return None

    try:
        from ultralytics import YOLO
        return YOLO(str(YOLO_PATH))

    except Exception as error:
        st.error(f"YOLO detector loading failed: {error}")
        return None


def classify_image(image, model, metadata):
    image_size = metadata["image_size"]

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        )
    ])

    image = image.convert("RGB")
    tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    confidence, predicted_index = torch.max(probabilities, dim=0)

    return {
        "prediction": metadata["classes"][predicted_index.item()],
        "confidence": confidence.item(),
        "probabilities": {
            metadata["classes"][i]: probabilities[i].item()
            for i in range(len(metadata["classes"]))
        }
    }


def show_hero(title, subtitle, tag="AEROVISION INTELLIGENCE"):
    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">{tag}</div>
            <h1>{title}</h1>
            <div class="glow-line"></div>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_metric(label, value, description=""):
    st.markdown(
        f"""
        <div class="metric">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div style="color:#8FAACB;font-size:11px;margin-top:7px;">
                {description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def show_overview():
    show_hero(
        "AeroVision AI",
        "An intelligent aerial vision platform for bird and drone "
        "classification, object detection, and visual analytics."
    )

    counts = get_dataset_counts()

    total_images = sum(counts.values())
    train_count = counts["train_Bird"] + counts["train_Drone"]
    val_count = counts["val_Bird"] + counts["val_Drone"]
    test_count = counts["test_Bird"] + counts["test_Drone"]

    model, metadata = load_classifier()
    detector = load_detector()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        show_metric("CLASSIFICATION IMAGES", f"{total_images:,}", "Across all splits")

    with col2:
        show_metric("TRAINING IMAGES", f"{train_count:,}", "Model training dataset")

    with col3:
        show_metric("VALIDATION IMAGES", f"{val_count:,}", "Validation dataset")

    with col4:
        show_metric("TEST IMAGES", f"{test_count:,}", "Held-out test dataset")

    st.markdown("## Platform Modules")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="panel">
                <h3>01 · Image Classification</h3>
                <p>Classify aerial images into Bird or Drone using a
                trained convolutional neural network.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="panel">
                <h3>02 · Object Detection</h3>
                <p>Locate aerial objects and visualize detection
                bounding boxes with the YOLO model.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="panel">
                <h3>03 · Dataset Explorer</h3>
                <p>Explore image distribution across training,
                validation, and testing datasets.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            """
            <div class="panel">
                <h3>04 · Performance Analytics</h3>
                <p>Review training history and model evaluation
                metrics when available.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("## System Status")

    col1, col2 = st.columns(2)

    with col1:
        if model is not None:
            st.success("Bird vs Drone classifier loaded successfully.")
        else:
            st.warning("Classification model not found. Train the CNN first.")

    with col2:
        if detector is not None:
            st.success("YOLO object detection model loaded successfully.")
        else:
            st.warning("YOLO model not found. Detection is unavailable.")


def show_classification():
    show_hero(
        "Image Classification",
        "Upload an aerial image and let AeroVision AI identify "
        "whether the object is a Bird or a Drone.",
        "VISION MODULE 01"
    )

    model, metadata = load_classifier()

    if model is None:
        st.error("The classification model is not available.")
        st.info("Train your model using: python train.py")
        return

    st.markdown("### Upload an Image")

    uploaded_file = st.file_uploader(
        "Choose an aerial image",
        type=["jpg", "jpeg", "png", "webp"],
        key="classification_upload"
    )

    if uploaded_file is None:
        st.info("Upload an image to begin classification.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except Exception as error:
        st.error(f"Could not read the uploaded image: {error}")
        return

    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.image(image, caption="Uploaded Aerial Image", use_container_width=True)

    with col2:
        st.markdown("### Classification Result")

        if st.button("Analyze Image", key="classify_button", use_container_width=True):
            with st.spinner("Analyzing image..."):
                try:
                    result = classify_image(image, model, metadata)

                    st.session_state["classification_result"] = result

                except Exception as error:
                    st.error(f"Classification failed: {error}")

        result = st.session_state.get("classification_result")

        if result is not None:
            st.markdown(
                f"""
                <div class="panel">
                    <div class="metric-label">PREDICTED CLASS</div>
                    <div class="metric-value">{result["prediction"]}</div>
                    <p>Model confidence: {result["confidence"] * 100:.2f}%</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("#### Class Probabilities")

            for label, probability in result["probabilities"].items():
                st.write(f"**{label}** — {probability * 100:.2f}%")
                st.progress(float(probability))

            st.caption(
                "Prediction is generated by the trained classifier. "
                "Confidence is not a guarantee of correctness."
            )

def show_detection():
    show_hero(
        "Object Detection",
        "Detect and localize aerial objects using the YOLO deep learning framework.",
        "VISION MODULE 02"
    )

    detector = load_detector()

    if detector is None:
        st.warning("YOLO model is not available.")
        st.info("Place your trained YOLO weights at models/best.pt.")
        return

    uploaded_file = st.file_uploader(
        "Upload an image for object detection",
        type=["jpg", "jpeg", "png", "webp"],
        key="detection_upload"
    )

    if uploaded_file is None:
        st.info("Upload an aerial image to begin object detection.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except Exception as error:
        st.error(f"Unable to read image: {error}")
        return

    st.image(image, caption="Original Image", use_container_width=True)

    confidence = st.slider(
        "Detection confidence threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.35,
        step=0.05
    )

    if st.button("Run Object Detection", use_container_width=True):
        with st.spinner("Detecting aerial objects..."):
            try:
                results = detector.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                result = results[0]
                annotated = result.plot()

                col1, col2 = st.columns(2)

                with col1:
                    st.image(
                        image,
                        caption="Original Image",
                        use_container_width=True
                    )

                with col2:
                    st.image(
                        annotated,
                        caption="Detection Output",
                        channels="BGR",
                        use_container_width=True
                    )

                boxes = result.boxes

                if boxes is None or len(boxes) == 0:
                    st.warning("No objects detected in this image.")
                else:
                    rows = []

                    for box in boxes:
                        class_id = int(box.cls[0].item())
                        class_name = result.names[class_id]
                        score = float(box.conf[0].item())

                        coordinates = [
                            round(value, 2)
                            for value in box.xyxy[0].tolist()
                        ]

                        rows.append({
                            "Detected Class": class_name,
                            "Confidence": round(score * 100, 2),
                            "X1": coordinates[0],
                            "Y1": coordinates[1],
                            "X2": coordinates[2],
                            "Y2": coordinates[3]
                        })

                    st.markdown("### Detection Summary")

                    st.metric("Objects Detected", len(rows))

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True
                    )

                    st.session_state["detection_rows"] = rows

            except Exception as error:
                st.error(f"Detection failed: {error}")


def show_dataset_explorer():
    show_hero(
        "Dataset Explorer",
        "Explore the distribution of Bird and Drone images "
        "across training, validation, and testing datasets.",
        "DATA MODULE 03"
    )

    counts = get_dataset_counts()

    df = pd.DataFrame([
        {
            "Split": split.title(),
            "Bird": counts[f"{split}_Bird"],
            "Drone": counts[f"{split}_Drone"]
        }
        for split in ["train", "val", "test"]
    ])

    df["Total"] = df["Bird"] + df["Drone"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Dataset Distribution")
        fig = px.bar(
            df,
            x="Split",
            y=["Bird", "Drone"],
            barmode="group",
            color_discrete_sequence=["#22D3EE", "#A78BFA"],
            title="Images by Dataset Split"
        )

        st.plotly_chart(
            dark_chart(fig),
            use_container_width=True
        )

    with col2:
        st.markdown("### Overall Class Distribution")

        total_bird = int(df["Bird"].sum())
        total_drone = int(df["Drone"].sum())

        pie = px.pie(
            names=["Bird", "Drone"],
            values=[total_bird, total_drone],
            hole=0.58,
            color_discrete_sequence=["#22D3EE", "#A78BFA"],
            title="Bird vs Drone Images"
        )

        st.plotly_chart(
            dark_chart(pie),
            use_container_width=True
        )

    st.markdown("### Dataset Statistics")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Dataset Health")

    total = int(df["Total"].sum())

    if total > 0:
        st.success(f"{total:,} classification images found.")
    else:
        st.warning("No classification images found. Check datasets/classification.")

    missing = []

    for split in ["train", "val", "test"]:
        for label in ["Bird", "Drone"]:
            if counts[f"{split}_{label}"] == 0:
                missing.append(f"{split}/{label}")

    if missing:
        st.warning("Empty or missing dataset folders: " + ", ".join(missing))
    else:
        st.success("All six classification folders contain images.")


def show_model_laboratory():
    show_hero(
        "Model Laboratory",
        "Inspect the trained classifier, its architecture, "
        "training configuration, and available checkpoints.",
        "RESEARCH MODULE 04"
    )

    model, metadata = load_classifier()

    col1, col2, col3 = st.columns(3)

    with col1:
        show_metric(
            "MODEL TYPE",
            "Custom CNN",
            "BirdDroneCNN architecture"
        )

    with col2:
        show_metric(
            "INPUT SIZE",
            "224 × 224",
            "RGB image input"
        )

    with col3:
        show_metric(
            "DEVICE",
            "CPU",
            "Inference execution"
        )

    st.markdown("### Model Checkpoint")

    if model is not None:
        st.success("Classifier checkpoint loaded successfully.")

        st.write("**Model classes:**", ", ".join(metadata["classes"]))
        st.write("**Image size:**", metadata["image_size"])

        parameters = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        st.metric(
            "Trainable Parameters",
            f"{parameters:,}"
        )

        with st.expander("View Model Architecture"):
            st.code(str(model), language="python")

    else:
        st.warning("No trained classifier checkpoint is available.")

    st.markdown("### YOLO Checkpoint")

    if YOLO_PATH.exists():
        st.success(f"YOLO weights found: {YOLO_PATH.name}")
    else:
        st.warning("YOLO weights not found at models/best.pt.")

    history_path = REPORT_PATH / "training_history.json"

    if history_path.exists():
        try:
            history = json.loads(
                history_path.read_text(encoding="utf-8")
            )

            st.markdown("### Latest Training History")
            st.json(history)

        except Exception as error:
            st.error(f"Could not read training history: {error}")
    else:
        st.info("Training history is not available yet.")

def show_performance_analytics():
    show_hero(
        "Performance Analytics",
        "Analyze training performance, validation accuracy, "
        "loss trends, and model evaluation results.",
        "ANALYTICS MODULE 05"
    )

    history_path = REPORT_PATH / "training_history.json"

    if not history_path.exists():
        st.warning("Training history is not available.")
        st.info("Run python train.py to generate training history.")
        return

    try:
        history = json.loads(
            history_path.read_text(encoding="utf-8")
        )
    except Exception as error:
        st.error(f"Could not load training history: {error}")
        return

    if not isinstance(history, list) or len(history) == 0:
        st.warning("Training history is empty or has an invalid format.")
        return

    df = pd.DataFrame(history)

    required = ["epoch", "train_loss", "val_loss", "val_accuracy"]

    if not all(column in df.columns for column in required):
        st.warning("Training history does not contain the required metrics.")
        st.dataframe(df, use_container_width=True)
        return

    best_accuracy = float(df["val_accuracy"].max())
    final_accuracy = float(df["val_accuracy"].iloc[-1])
    final_loss = float(df["val_loss"].iloc[-1])

    col1, col2, col3 = st.columns(3)

    with col1:
        show_metric(
            "BEST VALIDATION ACCURACY",
            f"{best_accuracy * 100:.2f}%",
            "Highest recorded validation accuracy"
        )

    with col2:
        show_metric(
            "FINAL VALIDATION ACCURACY",
            f"{final_accuracy * 100:.2f}%",
            "Last recorded epoch"
        )

    with col3:
        show_metric(
            "FINAL VALIDATION LOSS",
            f"{final_loss:.4f}",
            "Last recorded validation loss"
        )

    st.markdown("### Training and Validation Loss")

    loss_fig = go.Figure()

    loss_fig.add_trace(go.Scatter(
        x=df["epoch"],
        y=df["train_loss"],
        mode="lines+markers",
        name="Training Loss",
        line=dict(color="#22D3EE", width=3)
    ))

    loss_fig.add_trace(go.Scatter(
        x=df["epoch"],
        y=df["val_loss"],
        mode="lines+markers",
        name="Validation Loss",
        line=dict(color="#A78BFA", width=3)
    ))

    loss_fig.update_layout(
        title="Loss Across Training Epochs",
        xaxis_title="Epoch",
        yaxis_title="Loss"
    )

    st.plotly_chart(
        dark_chart(loss_fig),
        use_container_width=True
    )

    st.markdown("### Validation Accuracy")

    accuracy_fig = px.line(
        df,
        x="epoch",
        y="val_accuracy",
        markers=True,
        title="Validation Accuracy Across Epochs"
    )

    accuracy_fig.update_traces(
        line=dict(color="#22D3EE", width=3),
        marker=dict(size=9)
    )

    accuracy_fig.update_layout(
        xaxis_title="Epoch",
        yaxis_title="Accuracy"
    )

    st.plotly_chart(
        dark_chart(accuracy_fig),
        use_container_width=True
    )

    st.markdown("### Training History Table")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Training History",
        data=json.dumps(history, indent=4),
        file_name="aerovision_training_history.json",
        mime="application/json"
    )


def show_project_intelligence():
    show_hero(
        "Project Intelligence",
        "Explore the architecture, technology stack, "
        "objectives, and capabilities of AeroVision AI.",
        "INTELLIGENCE MODULE 06"
    )

    st.markdown("## Project Overview")

    st.markdown(
        """
        <div class="panel">
            <h3>AeroVision AI</h3>
            <p>
                AeroVision AI is a computer vision platform designed
                to distinguish birds from drones in aerial imagery
                and support object localization through deep learning.
            </p>
            <p>
                The platform combines image classification,
                object detection, dataset analysis, and model
                performance visualization in one interface.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("## Core Objectives")

    objectives = [
        "Identify birds and drones from aerial images.",
        "Apply deep learning for image classification.",
        "Locate objects using YOLO-based detection.",
        "Explore and analyze image datasets.",
        "Visualize training and validation performance.",
        "Provide an accessible interface for model experimentation."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.markdown("## Technology Stack")

    technologies = pd.DataFrame([
        ["Python", "Core programming language"],
        ["PyTorch", "Deep learning and CNN implementation"],
        ["Torchvision", "Image preprocessing and transformations"],
        ["YOLO / Ultralytics", "Object detection"],
        ["Streamlit", "Interactive web application"],
        ["Plotly", "Interactive charts and analytics"],
        ["Pandas", "Dataset analysis"]
    ], columns=["Technology", "Purpose"])

    st.dataframe(
        technologies,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("## System Architecture")

    st.markdown(
        """
        <div class="panel">
            <h3>01 · Input Layer</h3>
            <p>User uploads aerial images.</p>
        </div>
        <div class="panel">
            <h3>02 · Processing Layer</h3>
            <p>Images are resized, normalized, and prepared for inference.</p>
        </div>
        <div class="panel">
            <h3>03 · AI Model Layer</h3>
            <p>CNN performs classification and YOLO performs object detection.</p>
        </div>
        <div class="panel">
            <h3>04 · Output Layer</h3>
            <p>Predictions, confidence values, bounding boxes, and analytics are displayed.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("## Important Limitations")

    st.warning(
        "Predictions depend on training data quality, image resolution, "
        "lighting, object size, and model generalization. "
        "The application should not be treated as a certified "
        "aviation safety or surveillance system."
    )


def main():
    if "classification_result" not in st.session_state:
        st.session_state["classification_result"] = None

    st.sidebar.markdown(
        """
        <div style="padding:12px 4px 22px;">
            <div style="font-size:12px;letter-spacing:3px;color:#22D3EE;">
                AEROVISION AI
            </div>
            <div style="font-size:23px;font-weight:800;color:#60A5FA;margin-top:8px;">
                Intelligence
            </div>
            <div style="font-size:11px;color:#AFC4DF;margin-top:5px;">
                Aerial Vision Platform
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Navigation")

    pages = {
        "Overview": "🏠",
        "Image Classification": "🧠",
        "Object Detection": "🎯",
        "Dataset Explorer": "📊",
        "Model Laboratory": "🔬",
        "Performance Analytics": "📈",
        "Project Intelligence": "🛰️"
    }

    selected_page = st.sidebar.radio(
        "Select Module",
        list(pages.keys()),
        format_func=lambda page: f"{pages[page]}  {page}",
        label_visibility="collapsed"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### System Information")

    st.sidebar.caption("Platform: AeroVision AI")
    st.sidebar.caption("Framework: PyTorch + Streamlit")
    st.sidebar.caption("Execution: CPU")

    st.sidebar.markdown("---")

    if MODEL_PATH.exists():
        st.sidebar.success("CNN checkpoint available")
    else:
        st.sidebar.warning("CNN checkpoint missing")

    if YOLO_PATH.exists():
        st.sidebar.success("YOLO checkpoint available")
    else:
        st.sidebar.warning("YOLO checkpoint missing")

    st.sidebar.markdown("---")
    st.sidebar.caption("AeroVision AI · Computer Vision Platform")

    if selected_page == "Overview":
        show_overview()

    elif selected_page == "Image Classification":
        show_classification()

    elif selected_page == "Object Detection":
        show_detection()

    elif selected_page == "Dataset Explorer":
        show_dataset_explorer()

    elif selected_page == "Model Laboratory":
        show_model_laboratory()

    elif selected_page == "Performance Analytics":
        show_performance_analytics()

    elif selected_page == "Project Intelligence":
        show_project_intelligence()


if __name__ == "__main__":
    main()
