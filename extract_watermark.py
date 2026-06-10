import numpy as np
from scipy.fftpack import dct, idct
from PIL import Image

def dct2(block):
    return dct(dct(block.T, norm='ortho').T, norm='ortho')

def load_grayscale_512(path):
    """Muat foto -> grayscale 8-bit 512x512 (float untuk proses DCT)."""
    img = Image.open(path).convert('L')
    if img.size != (512, 512):
        img = img.resize((512, 512), Image.LANCZOS)
    return np.array(img, dtype=np.float64)

def bits_to_text(bits):
    """List bit (MSB-first per byte, UTF-8) -> string."""
    data = bytearray()
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for b in bits[i:i+8]:
            byte = (byte << 1) | int(b)
        data.append(byte)
    return data.decode('utf-8', errors='replace')

def extract_bits(img, n_bits, key=2024, pos1=(3, 4), pos2=(4, 3)):
    """Baca n_bits pertama dari blok-blok sesuai urutan kunci."""
    h, w = img.shape
    assert h % 8 == 0 and w % 8 == 0, "Dimensi harus kelipatan 8"
    nbx, nby = w // 8, h // 8
    total_blocks = nbx * nby

    if n_bits > total_blocks:
        raise ValueError(f"Minta {n_bits} bit melebihi kapasitas {total_blocks} blok")

    # urutan blok HARUS sama dengan saat embedding
    rng = np.random.RandomState(key)
    block_order = rng.permutation(total_blocks)

    bits = []
    for i in range(n_bits):
        idx = block_order[i]
        by, bx = (idx // nbx) * 8, (idx % nbx) * 8
        D = dct2(img[by:by+8, bx:bx+8])
        c1, c2 = D[pos1], D[pos2]
        # embedding: bit 1 -> c1 > c2 ; bit 0 -> c2 > c1
        bits.append(1 if c1 - c2 >= 0 else 0)
    return bits

def extract_watermark(path, key=2024, strength=25, pos1=(3, 4), pos2=(4, 3)):
    """Ekstrak pesan: baca header 16-bit (jumlah byte) lalu baca pesannya."""
    img = load_grayscale_512(path)

    # 1) baca header 16 bit -> jumlah byte pesan
    header_bits = extract_bits(img, 16, key=key, pos1=pos1, pos2=pos2)
    n_bytes = 0
    for b in header_bits:
        n_bytes = (n_bytes << 1) | b

    h, w = img.shape
    total_blocks = (h // 8) * (w // 8)
    n_total = 16 + n_bytes * 8
    if n_bytes <= 0 or n_total > total_blocks:
        print(f"Peringatan: header tidak masuk akal (n_bytes={n_bytes}). "
              "Kemungkinan kunci salah atau watermark rusak.")
        n_bytes = min(max(n_bytes, 0), (total_blocks - 16) // 8)
        n_total = 16 + n_bytes * 8

    # 2) baca seluruh payload, ambil bagian pesan (setelah 16 bit header)
    all_bits = extract_bits(img, n_total, key=key, pos1=pos1, pos2=pos2)
    msg_bits = all_bits[16:]
    text = bits_to_text(msg_bits)

    return text, n_bytes

# --- jalankan ---
if __name__ == "__main__":
    path = "wajah_watermarked.png"
    text, n_bytes = extract_watermark(path, key=2024, strength=40)
    print(f"Jumlah byte pesan : {n_bytes}")
    print(f"Pesan terbaca     : {repr(text)}")
