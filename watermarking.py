import numpy as np
from scipy.fftpack import dct, idct
from PIL import Image
from payload_watermark import build_payload

def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def idct2(block):
    return idct(idct(block.T, norm='ortho').T, norm='ortho')

def load_grayscale_512(path):
    """Muat foto -> grayscale 8-bit 512x512 (float untuk proses DCT)."""
    img = Image.open(path).convert('L')          # grayscale 8-bit
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.LANCZOS)
        print("Peringatan: foto di-resize ke 512x512. "
              "Idealnya foto sumber sudah 512x512.")
    return np.array(img, dtype=np.float64)

def embed_koch_zhao(img, payload_bits, key=2024, strength=25,
                    pos1=(3, 4), pos2=(4, 3)):
    h, w = img.shape
    assert h % 8 == 0 and w % 8 == 0, "Dimensi harus kelipatan 8"
    nbx, nby = w // 8, h // 8
    total_blocks = nbx * nby

    if len(payload_bits) > total_blocks:
        raise ValueError(f"Payload {len(payload_bits)} bit melebihi "
                         f"kapasitas {total_blocks} blok")

    # urutan blok acak berbasis kunci — HARUS sama saat ekstraksi
    rng = np.random.RandomState(key)
    block_order = rng.permutation(total_blocks)

    wm = img.copy()
    for i, bit in enumerate(payload_bits):
        idx = block_order[i]
        by, bx = (idx // nbx) * 8, (idx % nbx) * 8
        D = dct2(wm[by:by+8, bx:bx+8])

        c1, c2 = D[pos1], D[pos2]
        if bit == 1:                       # ingin c1 - c2 >= strength
            if c1 - c2 < strength:
                m = (c1 + c2) / 2.0
                c1, c2 = m + strength/2.0, m - strength/2.0
        else:                              # ingin c2 - c1 >= strength
            if c2 - c1 < strength:
                m = (c1 + c2) / 2.0
                c1, c2 = m - strength/2.0, m + strength/2.0
        D[pos1], D[pos2] = c1, c2

        wm[by:by+8, bx:bx+8] = idct2(D)

    return np.clip(np.round(wm), 0, 255).astype(np.uint8)

# --- jalankan ---
img = load_grayscale_512("wajah.png")        # ganti dengan foto wajahmu
payload = build_payload("Made Krisna Kusuma Wijaya")
wm = embed_koch_zhao(img, payload, key=2024, strength=40)
Image.fromarray(wm).save("wajah_watermarked.png")   # simpan PNG (lossless)