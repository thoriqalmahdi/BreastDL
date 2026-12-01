import os
import glob
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
from streamlit_cropper import st_cropper
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

# =====================================================================
# 1. KONFIGURASI HALAMAN & PARAMETER GLOBAL (IDENTIK DENGAN TRAINING)
# =====================================================================
st.set_page_config(
    page_title="USG Clinical AI - Classification & Segmentation",
    page_icon="🩺",
    layout="wide"
)

IMG_SIZE = 224
TARGET_CLASSES = ['Benign', 'Malignant', 'Normal']


# =====================================================================
# 2. PEMUATAN MODEL KLASIFIKASI & SEGMENTASI (DI-CACHE DI MEMORI)
# =====================================================================
@st.cache_resource
def load_classification_model(model_path: str):
    """Memuat model klasifikasi .keras dan menyiapkan ekstraktor raw logit."""
    if not model_path or not os.path.exists(model_path):
        return None, None, False

    base_model = tf.keras.models.load_model(model_path, compile=False)
    last_layer = base_model.layers[-1]
    logit_model = None
    has_softmax = False

    if isinstance(last_layer, tf.keras.layers.Softmax) or (
        isinstance(last_layer, tf.keras.layers.Activation)
        and getattr(last_layer.activation, "__name__", "") == "softmax"
    ):
        has_softmax = True
        try:
            logit_model = tf.keras.Model(inputs=base_model.inputs, outputs=last_layer.input)
        except Exception:
            logit_model = None
    elif getattr(getattr(last_layer, "activation", None), "__name__", "") == "softmax":
        has_softmax = True
        try:
            config = last_layer.get_config()
            config["activation"] = "linear"
            linear_dense = tf.keras.layers.Dense.from_config(config)
            raw_logits_tensor = linear_dense(last_layer.input)
            linear_dense.set_weights(last_layer.get_weights())
            logit_model = tf.keras.Model(inputs=base_model.inputs, outputs=raw_logits_tensor)
        except Exception:
            logit_model = None

    return base_model, logit_model, has_softmax


@st.cache_resource
def load_segmentation_model(model_path: str):
    """Memuat model segmentasi ResUNet .keras (compile=False agar aman dari custom dice_coef)."""
    if not model_path or not os.path.exists(model_path):
        return None
    return tf.keras.models.load_model(model_path, compile=False)


def predict_logits_and_probs(base_model, logit_model, has_softmax: bool, x_input: np.ndarray):
    """Menghitung raw logits dan probabilitas softmax."""
    raw_out = base_model.predict(x_input, verbose=0)[0]

    if has_softmax:
        probs = raw_out
        if logit_model is not None:
            logits = logit_model.predict(x_input, verbose=0)[0]
        else:
            logits = np.log(np.clip(probs, 1e-7, 1.0))
    else:
        logits = raw_out
        probs = tf.nn.softmax(logits).numpy()

    return logits, probs


# =====================================================================
# 3. PIPELINE PREPROCESSING (100% IDENTIK DENGAN TRAINING & INFERENCE)
# =====================================================================
def preprocess_realtime_crop(
    cropped_rgb: np.ndarray,
    img_size: int = 224,
    use_clahe: bool = True,
    clip_limit: float = 1.0
):
    """
    Urutan persis seperti saat training & pengujian segmentasi:
    1. Resize mempertahankan rasio aspek + Zero Padding (kanvas hitam 224x224)
    2. CLAHE (RGB -> GRAY -> CLAHE -> RGB)
    3. ResNet50 preprocess_input
    """
    h, w = cropped_rgb.shape[:2]
    scale = img_size / max(h, w)
    new_h = max(1, int(h * scale))
    new_w = max(1, int(w * scale))

    # 1. Zero Padding
    resized_img = cv2.resize(cropped_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas_img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    y_off = (img_size - new_h) // 2
    x_off = (img_size - new_w) // 2
    canvas_img[y_off:y_off + new_h, x_off:x_off + new_w] = resized_img

    # 2. CLAHE setelah Zero Padding
    if use_clahe:
        gray = cv2.cvtColor(canvas_img, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        canvas_img = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)

    visual_preprocessed = canvas_img.copy()

    # 3. Normalisasi ResNet50 (float32 rentang 0-255 -> zero-centered)
    x_tensor = np.expand_dims(canvas_img.astype(np.float32), axis=0)
    x_tensor = preprocess_input(x_tensor)

    pad_box = (x_off, y_off, new_w, new_h)
    return x_tensor, visual_preprocessed, pad_box


# =====================================================================
# 4. SIDEBAR KONFIGURASI MODEL & PARAMETER
# =====================================================================
with st.sidebar:
    st.header("⚙️ Konfigurasi Model")

    available_models = sorted(glob.glob("*.keras"))

    # Pilihan Model Klasifikasi
    st.subheader("1. Model Klasifikasi (CNN-MLP)")
    if available_models:
        default_cls_idx = next(
            (i for i, m in enumerate(available_models) if "resnet" in m.lower() or "cls" in m.lower()),
            0
        )
        cls_selected = st.selectbox("Pilih File Klasifikasi (.keras)", options=available_models, index=default_cls_idx)
        cls_model_path = st.text_input("Path Model Klasifikasi:", value=cls_selected)
    else:
        cls_model_path = st.text_input("Path Model Klasifikasi:", value="best_resnet50_ugm_us.keras")

    # Pilihan Model Segmentasi
    st.subheader("2. Model Segmentasi (ResUNet)")
    if available_models:
        default_seg_idx = next(
            (i for i, m in enumerate(available_models) if "unet" in m.lower() or "seg" in m.lower()),
            min(1, len(available_models) - 1)
        )
        seg_selected = st.selectbox("Pilih File Segmentasi (.keras)", options=available_models, index=default_seg_idx)
        seg_model_path = st.text_input("Path Model Segmentasi:", value=seg_selected)
    else:
        seg_model_path = st.text_input("Path Model Segmentasi:", value="resunet_best_model.keras")

    st.divider()
    st.subheader("Parameter Preprocessing & Segmentasi")
    use_clahe = st.toggle("Aktifkan CLAHE", value=True)
    clahe_clip = st.slider(
        "CLAHE Clip Limit",
        min_value=0.5,
        max_value=4.0,
        value=1.0,
        step=0.1,
        disabled=not use_clahe
    )
    seg_threshold = st.slider(
        "Threshold Mask Segmentasi",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Piksel dengan probabilitas > threshold dianggap area lesi/tumor (default: 0.50)"
    )

    st.divider()
    box_color = st.color_picker("Warna Garis Seleksi ROI", value="#00FFAA")

    st.divider()
    # st.caption(
    #     "**Catatan Uji Klinis:** Sistem ini merupakan perangkat lunak pendukung "
    #     "keputusan berbasis AI (*Decision Support System*) dan bukan pengganti "
    #     "diagnosis dokter spesialis radiologi."
    # )


# =====================================================================
# 5. ANTARMUKA UTAMA (KIRI: CROP + INPUT MODEL | KANAN: SEGMENTASI + KLASIFIKASI)
# =====================================================================
st.title("🩺 Sistem Klasifikasi & Segmentasi Citra USG")
st.markdown(
    "Unggah citra USG, lalu atur area persegi panjang ROI di **panel kiri**. "
    "**Pratinjau Input Model** (bawah kiri) serta **Hasil Segmentasi & Klasifikasi** (kanan) akan diperbarui secara *real-time*."
)

# Muat kedua model
cls_model, logit_model, has_softmax = load_classification_model(cls_model_path)
seg_model = load_segmentation_model(seg_model_path)

col_warn1, col_warn2 = st.columns(2)
with col_warn1:
    if cls_model is None:
        st.warning(f"⚠️ Model klasifikasi `{cls_model_path}` belum ditemukan.")
with col_warn2:
    if seg_model is None:
        st.warning(f"⚠️ Model segmentasi `{seg_model_path}` belum ditemukan.")

uploaded_file = st.file_uploader(
    "Unggah Citra USG (JPG, PNG, BMP, TIF)",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
)

if uploaded_file is not None:
    pil_image = Image.open(uploaded_file).convert("RGB")
    orig_w, orig_h = pil_image.size

    # Pembagian Utama: Kolom Kiri (Cropper + Pratinjau Input) & Kolom Kanan (Segmentasi + Klasifikasi)
    col_left, col_right = st.columns([1.15, 1.15], gap="large")

    # =================================================================
    # KOLOM KIRI: 1. CROPPING UTAMA & 2. PRATINJAU INPUT MODEL
    # =================================================================
    with col_left:
        st.subheader("1. Seleksi Area ROI")
        st.caption(f"Resolusi Citra Asli: **{orig_w} × {orig_h} px** | Tarik sudut/sisi kotak untuk menyesuaikan area.")

        cropped_pil = st_cropper(
            pil_image,
            realtime_update=True,
            box_color=box_color,
            aspect_ratio=None,
            return_type="image"
        )

        # Proses cropping ke pipeline preprocessing secara real-time
        cropped_np = np.array(cropped_pil)
        crop_h, crop_w = cropped_np.shape[:2]

        x_tensor, visual_preprocessed, (x_off, y_off, new_w, new_h) = preprocess_realtime_crop(
            cropped_np,
            img_size=IMG_SIZE,
            use_clahe=use_clahe,
            clip_limit=clahe_clip
        )

        st.divider()
        st.subheader("2. Pratinjau Input Model (224×224)")
        in_col1, in_col2 = st.columns(2)
        with in_col1:
            st.image(
                cropped_np,
                caption=f"Potongan ROI Asli ({crop_w}×{crop_h} px)",
                width=224
            )
        with in_col2:
            st.image(
                visual_preprocessed,
                caption="Zero Pad + CLAHE (Input Model)",
                width=224
            )

    # =================================================================
    # KOLOM KANAN: 3. HASIL SEGMENTASI & 4. NILAI LOGITS KLASIFIKASI
    # =================================================================
    with col_right:
        # --- BAGIAN ATAS KANAN: HASIL SEGMENTASI REAL-TIME ---
        st.subheader("3. Hasil Segmentasi")
        if seg_model is not None:
            seg_pred = seg_model.predict(x_tensor, verbose=0)[0].squeeze()
            mask_bin = (seg_pred > seg_threshold).astype(np.uint8)

            # Mask Biner (0 dan 255 untuk tampilan grayscale)
            mask_visual = (mask_bin * 255).astype(np.uint8)

            # Overlay hanya garis tepi (contour) di atas citra input
            overlay_visual = visual_preprocessed.copy()
            contours, _ = cv2.findContours(mask_visual, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(
                overlay_visual,
                contours,
                contourIdx=-1,
                color=(255, 0, 0),  # Warna garis tepi Merah (RGB); ubah ke (0, 255, 0) jika ingin Hijau
                thickness=2          # Ketebalan garis tepi dalam piksel (ubah ke 1 jika ingin lebih tipis)
            )

            # # Overlay Merah semi-transparan di atas citra input
            # vis_float = visual_preprocessed.astype(np.float32) / 255.0
            # overlay_float = vis_float.copy()
            # lesion_pixels = (mask_bin == 1)
            # overlay_float[lesion_pixels] = (
            #     overlay_float[lesion_pixels] * 0.5 + np.array([1.0, 0.0, 0.0], dtype=np.float32) * 0.5
            # )
            # overlay_visual = np.clip(overlay_float * 255.0, 0, 255).astype(np.uint8)

            # Persentase luas area terdeteksi di dalam area ROI aktif (non-padding)
            active_mask = mask_bin[y_off:y_off + new_h, x_off:x_off + new_w]
            lesion_ratio = (np.sum(active_mask) / max(1, active_mask.size)) * 100.0

            seg_col1, seg_col2 = st.columns(2)
            with seg_col1:
                st.image(
                    mask_visual,
                    caption=f"Prediction Mask Biner (Thr: {seg_threshold:.2f})",
                    width=224
                )
            with seg_col2:
                st.image(
                    overlay_visual,
                    caption=f"Overlay Mask (Boundary)",
                    width=224
                ) #{lesion_ratio:.1f}%
        else:
            st.info("Hubungkan file model segmentasi `.keras` pada sidebar untuk melihat Mask Biner & Overlay.")

        

        # --- BAGIAN BAWAH KANAN: HASIL KLASIFIKASI & NILAI LOGITS ---
        st.subheader("4. Probabilitas Klasifikasi")
        if cls_model is not None:
            logits, probs = predict_logits_and_probs(cls_model, logit_model, has_softmax, x_tensor)
            pred_idx = int(np.argmax(probs))
            pred_label = TARGET_CLASSES[pred_idx]
            pred_conf = probs[pred_idx] * 100

            if pred_label == "Malignant":
                st.error(f"🚨 Prediksi Utama: **{pred_label.upper()}** ({pred_conf:.2f}%)")
            elif pred_label == "Benign":
                st.warning(f"⚠️ Prediksi Utama: **{pred_label.upper()}** ({pred_conf:.2f}%)")
            else:
                st.success(f"✅ Prediksi Utama: **{pred_label.upper()}** ({pred_conf:.2f}%)")

            df_results = pd.DataFrame({
                "Kelas": TARGET_CLASSES,
                "Raw Logit": [f"{val:+.4f}" for val in logits],
                "Probabilitas (%)": [round(float(p) * 100, 2) for p in probs]
            })

            st.dataframe(
                df_results,
                hide_index=True,
                column_config={
                    "Probabilitas (%)": st.column_config.ProgressColumn(
                        "Probabilitas (%)",
                        format="%.2f%%",
                        min_value=0.0,
                        max_value=100.0,
                    )
                }
            )
        else:
            st.info("Hubungkan file model klasifikasi `.keras` pada sidebar untuk melihat nilai Logit dan Probabilitas.")