import io
import cv2, joblib, numpy as np, pandas as pd
import streamlit as st
from PIL import Image

st.set_page_config(page_title='Deteksi Bukti Pembayaran Palsu DANA', layout='centered')

CSS = '''
<style>
.block-container{padding-top:1.4rem;max-width:880px}
.hero{background:#17301f;color:#fffaf0;border-radius:16px;padding:22px 24px;margin-bottom:14px}
.hero .kicker{color:#f3c178;font-size:.78rem;letter-spacing:.12em;font-weight:700;text-transform:uppercase}
.hero h1{color:#fffaf0;font-size:1.75rem;line-height:1.2;margin:.35rem 0 .45rem;padding:0}
.hero p{color:#d6e2d6;margin:0;font-size:.95rem;line-height:1.45}
.steps{display:flex;gap:10px;margin:4px 0 14px;flex-wrap:wrap}
.step{flex:1;min-width:160px;background:#fffaf0;border:1px solid #d9c49a;border-radius:12px;padding:10px 12px;font-size:.88rem;color:#1b2a1f;line-height:1.35}
.step b{color:#b1430e;display:block;font-size:.95rem;margin-bottom:2px}
.card{border-radius:16px;padding:18px 20px;margin:6px 0 14px}
.card.palsu{background:#fbe3cd;border:2px solid #b1430e}
.card.asli{background:#dfeadf;border:2px solid #2f5d3f}
.card .lbl{font-size:.78rem;letter-spacing:.12em;font-weight:700;text-transform:uppercase;color:#3d4b40}
.card .big{font-size:2.6rem;font-weight:800;line-height:1.05;margin-top:2px}
.card.palsu .big{color:#9a3412}
.card.asli .big{color:#2f5d3f}
.bar{height:14px;background:#e7d7b6;border-radius:8px;overflow:hidden;margin:12px 0 5px}
.bar div{height:100%;background:#b1430e}
.small{font-size:.85rem;color:#3d4b40}
.card p{margin:.6rem 0 0;font-size:.95rem;line-height:1.45;color:#1b2a1f}
.note{background:#fffaf0;border:1px solid #d9c49a;border-radius:12px;padding:10px 14px;font-size:.85rem;color:#3d4b40;margin-top:16px;line-height:1.45}
.foot{text-align:center;font-size:.8rem;color:#3d4b40;margin-top:22px;line-height:1.5}
</style>
'''
st.markdown(CSS, unsafe_allow_html=True)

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

def peta_ela(img):
    e = ela_intensity(img, ELA_Q)
    batas = max(float(np.percentile(e, 99.5)), 1e-6)
    s = np.clip(e / batas * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(s, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

def persen(x):
    return f'{x * 100:.1f}%'.replace('.', ',')

def kelompok(nama):
    if nama.startswith('ela_'): return 'ELA'
    if nama in ('edge_density', 'noise_std'): return 'Tepi dan derau'
    if nama in ('entropy', 'local_contrast'): return 'Statistik global'
    return 'Warna'

st.markdown('''
<div class="hero">
  <div class="kicker">Data Science Capstone Project &middot; Sains Data UTY</div>
  <h1>Deteksi Bukti Pembayaran Palsu DANA</h1>
  <p>Unggah tangkapan layar bukti pembayaran DANA. Model membaca jejak kompresi pada piksel citra untuk menilai apakah struk tersebut pernah disunting.</p>
</div>
<div class="steps">
  <div class="step"><b>1. Unggah</b>tangkapan layar struk DANA (PNG atau JPG)</div>
  <div class="step"><b>2. Diperiksa</b>15 fitur citra dihitung, termasuk Error Level Analysis</div>
  <div class="step"><b>3. Hasil</b>label asli atau palsu beserta probabilitasnya</div>
</div>
''', unsafe_allow_html=True)

berkas = st.file_uploader('Unggah tangkapan layar bukti pembayaran DANA', type=['png', 'jpg', 'jpeg'])

if berkas is not None:
    try:
        gambar = Image.open(berkas)
        gambar.load()
    except Exception:
        st.error('Berkas tidak dapat dibaca sebagai gambar. Coba unggah berkas PNG atau JPG lain.')
        st.stop()

    with st.spinner('Memeriksa jejak suntingan...'):
        img = ke_jpg95(gambar)
        fitur = extract(img)
        x = pd.DataFrame([fitur])[FEATS]
        p = float(MODEL.predict_proba(x)[0, 1])
        peta = peta_ela(img)

    label = 'PALSU' if p >= 0.5 else 'ASLI'
    kelas = 'palsu' if label == 'PALSU' else 'asli'
    ket = ('Pola galat kompresi pada struk ini lebih mirip struk yang pernah disunting.'
           if label == 'PALSU' else
           'Pola galat kompresi pada struk ini lebih mirip struk asli yang tidak disunting.')
    st.markdown(f'''
    <div class="card {kelas}">
      <div class="lbl">Hasil deteksi</div>
      <div class="big">{label}</div>
      <div class="bar"><div style="width:{p * 100:.1f}%"></div></div>
      <div class="small">Probabilitas palsu {persen(p)} &middot; probabilitas asli {persen(1 - p)}</div>
      <p>{ket}</p>
    </div>
    ''', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.image(gambar, caption='Struk yang diunggah')
    with c2:
        st.image(peta, caption=f'Peta Error Level Analysis (kualitas {ELA_Q}): makin terang, makin besar galat kompresinya')

    with st.expander('Lihat 15 nilai fitur yang dihitung'):
        tabel = pd.DataFrame({
            'Kelompok': [kelompok(f) for f in FEATS],
            'Fitur': [f.replace(f'_q{ELA_Q}', '') for f in FEATS],
            'Nilai': [round(float(fitur[f]), 4) for f in FEATS],
        })
        st.table(tabel.set_index('Fitur'))

with st.expander('Tentang model'):
    st.markdown('''
- **Algoritma:** Random Forest (300 pohon) dengan 15 fitur citra.
- **Data:** 96 tangkapan layar DANA, 48 asli dan 48 palsu yang dibuat dengan Canva.
- **Kinerja pada pengujian penelitian:** accuracy 0,95 dan recall palsu 1,00 pada 20 citra uji, serta rata-rata accuracy 0,940 pada 20 pembagian data acak.
- **Fitur paling berpengaruh:** Error Level Analysis, dengan kontribusi 56,9%.
''')

st.markdown('''
<div class="note"><b>Batas penggunaan.</b> Model hanya berlaku untuk tangkapan layar DANA yang belum dikompres ulang.
Foto layar, gambar yang sudah dikirim lewat aplikasi pesan, atau struk platform lain dapat menghasilkan prediksi yang salah.
Hasil deteksi bersifat pendukung dan tidak menggantikan pengecekan mutasi rekening. Gambar yang diunggah tidak disimpan.</div>
<div class="foot">Muh. Dewo Setyo Bhayangkara &middot; Program Studi Sains Data<br>Universitas Teknologi Yogyakarta &middot; 2026</div>
''', unsafe_allow_html=True)
