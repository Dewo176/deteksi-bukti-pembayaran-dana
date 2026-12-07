import io
import cv2, joblib, numpy as np, pandas as pd
import streamlit as st
from PIL import Image

@st.cache_resource
def muat_model():
    return joblib.load('model_rf_dana.joblib')

paket = muat_model()
MODEL, FEATS, ELA_Q = paket['model'], paket['feats'], paket['ela_q']

def ke_jpg95(img):
    buf = io.BytesIO(); img.convert('RGB').save(buf, 'JPEG', quality=95); buf.seek(0)
    return Image.open(buf).convert('RGB')

def ela_intensity(img, q):
    buf = io.BytesIO(); img.save(buf, 'JPEG', quality=q); buf.seek(0)
    re_ = Image.open(buf).convert('RGB')
    d = np.abs(np.asarray(img, np.int16) - np.asarray(re_, np.int16))
    return d.mean(axis=2)

def extract(img):
    rgb = np.asarray(img); gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY); f = {}
    for i, c in enumerate('rgb'):
        f[f'{c}_mean'] = rgb[..., i].mean(); f[f'{c}_std'] = rgb[..., i].std()
    f['sat_mean'] = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1].mean()
    edge = cv2.Canny(gray, 50, 150) > 0
    f['edge_density'] = edge.mean()
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    f['noise_std'] = (gray.astype(float) - blur.astype(float)).std()
    p = np.bincount(gray.ravel(), minlength=256) / gray.size; p = p[p > 0]
    f['entropy'] = -(p * np.log2(p)).sum()
    H, W = gray.shape; h, w = H // 8 * 8, W // 8 * 8
    blk = gray[:h, :w].astype(float).reshape(h//8, 8, w//8, 8).swapaxes(1, 2).reshape(-1, 64)
    f['local_contrast'] = blk.std(axis=1).mean()
    e = ela_intensity(img, ELA_Q)
    f[f'ela_mean_q{ELA_Q}'] = e.mean(); f[f'ela_std_q{ELA_Q}'] = e.std()
    f[f'ela_max_q{ELA_Q}'] = e.max()
    f[f'ela_at_edge_q{ELA_Q}'] = e[edge].mean() if edge.any() else 0.0
    return f

def prediksi_gambar(gambar):
    x = pd.DataFrame([extract(ke_jpg95(gambar))])[FEATS]
    p = float(MODEL.predict_proba(x)[0, 1])
    return ('PALSU' if p >= 0.5 else 'ASLI'), p

st.set_page_config(page_title='Deteksi Bukti Pembayaran Palsu DANA')
st.title('Deteksi Bukti Pembayaran Palsu DANA')
st.caption('Model Random Forest berbasis 15 fitur citra (Error Level Analysis, warna, tepi dan derau, '
           'statistik global), dilatih pada 96 tangkapan layar bukti pembayaran DANA. '
           'Hasil hanya berlaku untuk tangkapan layar DANA yang belum dikompres ulang. '
           'Foto layar, gambar kiriman aplikasi pesan, atau struk platform lain dapat menghasilkan '
           'prediksi yang salah. Gambar yang diunggah tidak disimpan.')

berkas = st.file_uploader('Unggah tangkapan layar bukti pembayaran DANA', type=['png', 'jpg', 'jpeg'])
if berkas is not None:
    gambar = Image.open(berkas)
    st.image(gambar, width=300)
    with st.spinner('Memeriksa...'):
        label, p = prediksi_gambar(gambar)
    if label == 'PALSU':
        st.error(f'Hasil deteksi: PALSU (probabilitas palsu {p:.2%})')
    else:
        st.success(f'Hasil deteksi: ASLI (probabilitas asli {1 - p:.2%})')
    st.write(f'Probabilitas palsu: {p:.2%} | Probabilitas asli: {1 - p:.2%}')
    st.caption('Data Science Capstone Project — Muh. Dewo Setyo Bhayangkara, Sains Data UTY')
