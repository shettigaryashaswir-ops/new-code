import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import os
import requests
from streamlit_image_coordinates import streamlit_image_coordinates
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import pickle

# ==========================================
# STEP 1: WEB PAGE CONFIGURATION & TITLE
# ==========================================
st.set_page_config(page_title="Advanced Color Detector Pro", layout="wide")
st.title(" Advanced Color Detector Pro")
st.write("Identify 865+ shades using **CIEDE2000** & **KNN algorithms** for human-perception accuracy!")

# ==========================================
# STEP 2: COLOR DATASET LOADING
# ==========================================
CSV_URL = "https://raw.githubusercontent.com/cheerfulstoic/colours/master/colours.csv"
CSV_FILE = "colors_dataset.csv"

@st.cache_data
def load_dataset():
    if not os.path.exists(CSV_FILE):
        try:
            response = requests.get(CSV_URL)
            response.raise_for_status()
            with open(CSV_FILE, "wb") as f:
                f.write(response.content)
        except requests.RequestException as e:
            st.error(f"Failed to download dataset: {e}")
            st.stop()
    
    df = pd.read_csv(CSV_FILE)
    if 'R' not in df.columns:
        df = pd.read_csv(CSV_FILE, names=["color_name", "hex", "R", "G", "B"], header=None)
    return df

color_df = load_dataset()

# ==========================================
# STEP 3: COLOR SPACE CONVERSION FUNCTIONS
# ==========================================
def rgb_to_lab(r, g, b):
    """Convert RGB to CIE LAB color space for perceptual uniformity."""
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    
    def linearize(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    
    r, g, b = linearize(r), linearize(g), linearize(b)
    
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    
    x_ref, y_ref, z_ref = 0.95047, 1.00000, 1.08883
    x, y, z = x / x_ref, y / y_ref, z / z_ref
    
    def f(t):
        return t ** (1/3) if t > 0.008856 else (7.787 * t) + (16 / 116)
    
    L = (116 * f(y)) - 16
    a = 500 * (f(x) - f(y))
    b_val = 200 * (f(y) - f(z))
    
    return L, a, b_val

def calculate_delta_e_2000(lab1, lab2):
    """Simplified CIEDE2000 Delta E calculation."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    
    kL = kC = kH = 1.0
    
    dL = L2 - L1
    dA = a2 - a1
    dB = b2 - b1
    
    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    dC = C2 - C1
    
    dH = np.sqrt(max(0, dA**2 + dB**2 - dC**2))
    
    SL = 1.0
    SC = 1.0 + 0.045 * C1
    SH = 1.0 + 0.015 * C1
    
    delta_e = np.sqrt((dL / (kL * SL))**2 + (dC / (kC * SC))**2 + (dH / (kH * SH))**2)
    
    return delta_e

# ==========================================
# STEP 4: ADVANCED COLOR IDENTIFICATION ENGINES
# ==========================================

def identify_shade_euclidean(r, g, b):
    """Original Euclidean distance in RGB space."""
    distances = np.sqrt(
        (color_df['R'] - r) ** 2 + 
        (color_df['G'] - g) ** 2 + 
        (color_df['B'] - b) ** 2
    )
    min_idx = distances.idxmin()
    min_distance = distances[min_idx]
    max_possible_dist = 441.67
    accuracy = max(0.0, (1.0 - (min_distance / max_possible_dist)) * 100)
    return color_df.loc[min_idx, 'color_name'], round(accuracy, 2), min_distance

def identify_shade_delta_e(r, g, b):
    """CIEDE2000 Delta E - Perceptually accurate color matching."""
    target_lab = rgb_to_lab(r, g, b)
    
    distances = []
    for idx, row in color_df.iterrows():
        ref_lab = rgb_to_lab(row['R'], row['G'], row['B'])
        delta_e = calculate_delta_e_2000(target_lab, ref_lab)
        distances.append(delta_e)
    
    distances = np.array(distances)
    min_idx = np.argmin(distances)
    min_distance = distances[min_idx]
    
    accuracy = max(0.0, (1.0 - (min_distance / 50.0)) * 100)
    
    return color_df.iloc[min_idx]['color_name'], round(accuracy, 2), min_distance

@st.cache_resource
def train_knn_model():
    """Train K-Nearest Neighbors model on LAB color space."""
    X = []
    y = []
    
    for idx, row in color_df.iterrows():
        lab = rgb_to_lab(row['R'], row['G'], row['B'])
        X.append(lab)
        y.append(row['color_name'])
    
    X = np.array(X)
    y = np.array(y)
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean')
    knn.fit(X_scaled, y)
    
    return knn, scaler

def identify_shade_knn(r, g, b):
    """K-Nearest Neighbors classification in LAB space."""
    knn, scaler = train_knn_model()
    
    target_lab = np.array([rgb_to_lab(r, g, b)])
    target_scaled = scaler.transform(target_lab)
    
    prediction = knn.predict(target_scaled)[0]
    probabilities = knn.predict_proba(target_scaled)[0]
    
    confidence = max(probabilities) * 100
    
    matching_row = color_df[color_df['color_name'] == prediction].iloc[0]
    actual_distance = np.sqrt((r - matching_row['R'])**2 + (g - matching_row['G'])**2 + (b - matching_row['B'])**2)
    
    return prediction, round(confidence, 2), actual_distance

# ==========================================
# STEP 5: SIDEBAR & USER INPUT INTERFACE
# ==========================================
st.sidebar.header("⚙️ Settings")

algorithm = st.sidebar.selectbox(
    "Choose Detection Algorithm:",
    (" Euclidean Distance (RGB)", 
     " CIEDE2000 Delta E (Perceptual)", 
     " K-Nearest Neighbors (ML)")
)

mode = st.sidebar.radio("Choose Input Method:", ("📤 Upload an Image", "📷 Take a Webcam Photo"))

show_tech_details = st.sidebar.checkbox("📖 Show Technical Details", value=False)

target_image = None

if mode == "📤 Upload an Image":
    uploaded_file = st.file_uploader("Choose an image file...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        target_image = Image.open(uploaded_file).convert("RGB")

elif mode == "📷 Take a Webcam Photo":
    webcam_file = st.camera_input("Snapshot an object")
    if webcam_file is not None:
        target_image = Image.open(webcam_file).convert("RGB")

# ==========================================
# STEP 6: TECHNICAL INFO PANEL
# ==========================================
if show_tech_details:
    with st.expander("📖 How Each Algorithm Works"):
        st.markdown("""
        ###  Euclidean Distance (RGB)
        - **Method**: Measures straight-line distance in 3D RGB color space
        - **Formula**: `√[(R₂-R₁)² + (G₂-G₁)² + (B₂-B₁)²]`
        - **Pros**: Fast, simple calculation
        - **Cons**: Doesn't match human perception
        
        ###  CIEDE2000 Delta E (Perceptual)
        - **Method**: Converts to CIE LAB, calculates perceptual difference
        - **Delta E < 2**: Imperceptible difference
        - **Delta E 2-10**: Perceptible through close observation
        - **Delta E > 10**: Obvious difference
        
        ###  K-Nearest Neighbors (Machine Learning)
        - **Method**: Classifies based on 5 most similar colors in LAB space
        - **Pros**: Probabilistic confidence, handles edge cases
        - **Cons**: Requires model training
        """)

# ==========================================
# STEP 7: INTERACTIVE COLOR DETECTION
# ==========================================
if target_image is not None:
    st.info(" **Click on any pixel** in the image below to detect its color!")
    
    target_image.thumbnail((600, 600))
    img_width, img_height = target_image.size
    
    value = streamlit_image_coordinates(target_image, width=img_width, key="color_picker")
    
    if value is not None:
        x, y = value["x"], value["y"]
        
        if x < img_width and y < img_height:
            # FIXED: Correct RGB extraction
            img_array = np.array(target_image)
            pixel = img_array[y, x]
            r, g, b = int(pixel[0]), int(pixel[1]), int(pixel[2])
            
            if algorithm == " Euclidean Distance (RGB)":
                shade_name, accuracy, distance = identify_shade_euclidean(r, g, b)
                algo_info = "RGB Euclidean Distance"
            elif algorithm == " CIEDE2000 Delta E (Perceptual)":
                shade_name, accuracy, distance = identify_shade_delta_e(r, g, b)
                algo_info = "CIE Delta E 2000"
            else:
                shade_name, accuracy, distance = identify_shade_knn(r, g, b)
                algo_info = "K-Nearest Neighbors"
            
            hex_color = f"#{r:02x}{g:02x}{b:02x}"
            lab_color = rgb_to_lab(r, g, b)
            
            # --- DISPLAY RESULTS ---
            st.markdown("---")
            st.subheader(" Detection Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"""
                <div style="text-align: center; padding: 20px;">
                    <div style="background-color: {hex_color}; width: 120px; height: 120px; 
                    border-radius: 15px; border: 4px solid #333; box-shadow: 0px 6px 15px rgba(0,0,0,0.4);
                    margin: 0 auto;">
                    </div>
                    <p style="margin-top: 10px; font-weight: bold;">Detected Color</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.metric(" Identified Shade", shade_name)
                st.metric(" Confidence", f"{accuracy}%")
                st.metric(" Distance", f"{distance:.2f}")
            
            with col3:
                st.info(f"""
                **Color Values:**
                - RGB: `[{r}, {g}, {b}]`
                - HEX: `{hex_color}`
                - LAB: `[{lab_color[0]:.1f}, {lab_color[1]:.1f}, {lab_color[2]:.1f}]`
                """)
            
            # --- ACCURACY INTERPRETATION ---
            st.markdown("###  Accuracy Interpretation")
            
            if accuracy >= 90:
                st.success(f" **Excellent Match!** Using {algo_info}, the system is **{accuracy}%** confident this is **{shade_name}**.")
            elif accuracy >= 75:
                st.warning(f" **Good Match** ({algo_info}). **{accuracy}%** confidence.")
            elif accuracy >= 50:
                st.warning(f" **Moderate Match** ({algo_info}). **{accuracy}%** confidence.")
            else:
                st.error(f"❗ **Low Confidence** ({algo_info}). Only **{accuracy}%** confident.")
            
            # --- ALGORITHM COMPARISON ---
            if st.checkbox(" Compare All Algorithms"):
                st.markdown("### Cross-Algorithm Comparison")
                
                euc_name, euc_acc, euc_dist = identify_shade_euclidean(r, g, b)
                de_name, de_acc, de_dist = identify_shade_delta_e(r, g, b)
                knn_name, knn_acc, knn_dist = identify_shade_knn(r, g, b)
                
                comparison_df = pd.DataFrame({
                    "Algorithm": ["Euclidean RGB", "Delta E 2000", "KNN Classifier"],
                    "Detected Shade": [euc_name, de_name, knn_name],
                    "Confidence %": [euc_acc, de_acc, knn_acc],
                    "Distance": [f"{euc_dist:.2f}", f"{de_dist:.2f}", f"{knn_dist:.2f}"]
                })
                
                st.table(comparison_df)
                
                if euc_name == de_name == knn_name:
                    st.success(f" All algorithms agree: **{euc_name}**")
                else:
                    st.info("Different algorithms detected different shades - normal for complex colors!")
else:
    st.info(" Please upload an image or take a webcam photo to begin color detection.")

# ==========================================
# FOOTER
# ==========================================
st.markdown("---")
st.caption("Built with Streamlit | Color dataset: 865+ shades | Algorithms: RGB, CIEDE2000, KNN")