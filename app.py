# ===================== Step 1: Imports =====================
import streamlit as st
import torch
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image
from torchvision.models import vit_b_16
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt
import random
import os

# ===================== Step 2: Reproducibility =====================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ===================== Step 3: Page Config & Styling =====================
st.set_page_config(page_title="Cancer Detection Dashboard", layout="wide")

page_style = """
<style>
    .stApp {
        background-image: url("https://www.shutterstock.com/image-photo/research-developement-concept-background-scientist-600nw-2235597941.jpg");
        background-size: cover;
        background-attachment: fixed;
        background-repeat: no-repeat;
    }

    .stApp > div {
        background-color: rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px;
    }

    h1 {
        text-align: center;
        font-size: 60px;
        color: #003366 !important;
        text-shadow: 2px 2px 6px rgba(255,255,255,0.8);
        font-weight: bold;
    }

    h2 {
        text-align: center;
        font-size: 40px;
        color: #005a9c !important;
        text-shadow: 1px 1px 5px rgba(255,255,255,0.8);
        font-weight: bold;
    }

    button[kind="primary"] {
        font-size: 20px !important;
        background-color: #ffcc00 !important;
        color: black !important;
        border-radius: 10px;
        font-weight: bold;
        box-shadow: 0px 4px 8px rgba(0,0,0,0.2);
    }

    /* Font for all text elements */
    html, body, [class*="block-container"] {
        font-size: 18px !important;
        color: #111 !important;
        font-weight: 500 !important;
        text-shadow: 1px 1px 2px rgba(255,255,255,0.5);
    }

    /* Success */
    div[data-testid="stAlert-success"] {
        background-color: #e6ffec !important;
        border-left: 10px solid #00c851 !important;
        color: black !important;
        font-size: 18px !important;
        font-weight:bold;
        padding: 16px;
        border-radius: 10px;
    }

    /* Error */
    div[data-testid="stAlert-error"] {
        background-color: #ffeaea !important;
        border-left: 10px solid #ff4444 !important;
        color: #cc0000 !important;
        font-size: 18px !important;
        font-weight: bold;
        padding: 16px;
        border-radius: 10px;
    }
</style>
"""

st.markdown(page_style, unsafe_allow_html=True)

# ===================== Step 4: Device Setup =====================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== Step 5: Preprocessing =====================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# ===================== Step 6: Load ViT Model with Trained Binary Classifier =====================
vit_model = vit_b_16(weights="IMAGENET1K_V1").to(device)
vit_model.heads.head = torch.nn.Linear(vit_model.heads.head.in_features, 1)  # Binary head
model_path = "vit_cancer_model.pth"

if os.path.exists(model_path):
    vit_model.load_state_dict(torch.load(model_path, map_location=device))
    vit_model.eval()
else:
    st.error("❌ Trained model file `vit_cancer_model.pth` not found. Please add it to the same directory.")
    st.stop()

# ===================== Step 7: Sidebar Info =====================
st.sidebar.title("📁 Dataset & Model Info")
st.sidebar.markdown("""
[UBC TMA Images (Kaggle)](https://www.kaggle.com/datasets/gmhost/ubc-tma-images)  
- Urinary bladder histopathology slides  
- Tissue Microarray format (TMA)  
""")
st.sidebar.header("📊 Model Performance")
st.sidebar.metric(label="Validation Accuracy", value="91.7%")

# ===================== Step 8: Utility Functions =====================
def is_tissue_image(image_np):
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, np.array([140, 50, 50]), np.array([180, 255, 255]))
    return np.mean(mask) > 20

def color_separation(image_np):
    hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    mask_red = cv2.inRange(hsv, np.array([0, 50, 50]), np.array([10, 255, 255]))
    mask_blue = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([140, 255, 255]))
    return cv2.bitwise_and(image_np, image_np, mask=mask_red + mask_blue)

def watershed_segmentation(image_np):
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    distance = distance_transform_edt(thresh)
    local_max = peak_local_max(distance, labels=thresh, min_distance=20)
    markers = np.zeros_like(gray, dtype=np.int32)
    markers[local_max[:, 0], local_max[:, 1]] = np.arange(1, local_max.shape[0] + 1)
    return watershed(-distance, markers, mask=thresh)

def detect_cancer(tensor):
    with torch.no_grad():
        output = vit_model(tensor)  # Shape: [1, 1]
        prob = torch.sigmoid(output.squeeze()).item()
    return round(prob * 100, 2)

# ===================== Step 9: App Header =====================
st.title("🔬 AI-Powered Cancer Detection")
st.header("Multi-Image Histopathology Analysis Dashboard")
st.markdown("Upload up to **10 tissue images** to assess potential cancer risk using ViT-based analysis.")

# ===================== Step 10: File Upload =====================
uploaded_files = st.file_uploader(
    "📤 Upload Histopathology Images",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# ===================== Step 11: Process Images =====================
sample_names = []
probabilities = []
bar_colors = []
stored_probs = []

if uploaded_files:
    if len(uploaded_files) > 10:
        st.warning("⚠️ Please upload no more than 10 images.")
    else:
        tissue_idx = 1
        for uploaded_file in uploaded_files:
            image = Image.open(uploaded_file).convert("RGB")
            img_np = np.array(image)

            if is_tissue_image(img_np):
                tensor = transform(image).unsqueeze(0).to(device)
                prob = detect_cancer(tensor)
                stored_probs.append((tissue_idx, image, img_np, prob))
                tissue_idx += 1
            else:
                st.warning(f"❌ Skipping non-tissue image: `{uploaded_file.name}`")

# ===================== Step 12: Display Results =====================
for sample_num, image, img_np, prob in stored_probs:
    st.markdown(f"---\n## 🧪 Sample #{sample_num}")
    st.success("✅ Tissue structure detected.")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📌 Original Image**")
        st.image(image, use_container_width=True)
    with col2:
        st.markdown("**🎨 Color Separation**")
        st.image(color_separation(img_np), use_container_width=True)
    with col3:
        st.markdown("**🔬 Nuclei Segmentation**")
        st.image(watershed_segmentation(img_np), clamp=True, use_container_width=True)

    st.markdown(f"**🧪 Cancer Probability:** `{prob:.2f}%`")
    if prob > 50:
        st.error("🔴 High Risk of Cancer Detected")
    else:
        st.success("🟢 Low Risk - Likely Normal Tissue")

    sample_names.append(f"Sample {sample_num}")
    probabilities.append(prob)
    bar_colors.append('crimson' if prob > 50 else 'green')

# ===================== Step 13: Sidebar Summary =====================
if probabilities:
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔬 Summary")
    st.sidebar.markdown(f"- 🔴 High Risk Samples: **{bar_colors.count('crimson')}**")
    st.sidebar.markdown(f"- 🟢 Low Risk Samples: **{bar_colors.count('green')}**")
    st.sidebar.caption("🟥 = Prob > 50%  \n🟩 = Prob ≤ 50%")

# ===================== Step 14: Summary Bar Chart =====================
if sample_names:
    st.markdown("---")
    st.subheader("📊 Cancer Probability Summary")

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(sample_names, probabilities, color=bar_colors)
    ax.axhline(50, color='gray', linestyle='--', linewidth=1, label="Threshold (50%)")
    for bar, prob in zip(bars, probabilities):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{prob:.1f}%", ha='center')
    ax.set_ylabel("Cancer Probability (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Predicted Cancer Risk per Sample")
    ax.legend()
    st.pyplot(fig)

    st.markdown("""
    <div style='display: flex; align-items: center; gap: 20px;'>
        <div style='width: 20px; height: 20px; background-color: crimson; display: inline-block;'></div>
        <span style='font-size:30px;'>🔴 High Risk (Prob > 50%)</span>
        <div style='width: 20px; height: 20px; background-color: green; display: inline-block; margin-left: 40px;'></div>
        <span style='font-size:30px;'>🟢 Low Risk (Prob ≤ 50%)</span>
    </div>
    """, unsafe_allow_html=True)
