import numpy as np
from PIL import Image
def text_to_bits(text):
    """String -> list bit (MSB-first per byte), encoding UTF-8."""
    data = text.encode('utf-8')
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits

def build_payload(name):
    """
    Payload = [header 16-bit: jumlah byte pesan] + [bit nama].
    Header dipakai ekstraktor untuk tahu kapan berhenti membaca.
    """
    msg_bits = text_to_bits(name)
    n_bytes = len(name.encode('utf-8'))
    header = [(n_bytes >> i) & 1 for i in range(15, -1, -1)]  # 16 bit
    return header + msg_bits

def bits_to_image(bits, width=None, scale=20, path="payload.png"):
    """
    Petakan list bit -> citra biner (1=putih, 0=hitam), lalu perbesar
    agar terlihat. Mengembalikan (citra, info bentuk).
    """
    arr = np.array(bits, dtype=np.uint8)
    n = len(arr)

    if width is None:                       # default: paling mendekati persegi
        width = int(np.ceil(np.sqrt(n)))
    height = int(np.ceil(n / width))
    pad = width * height - n
    if pad:                                 # lengkapi sisa grid dengan 0
        arr = np.concatenate([arr, np.zeros(pad, dtype=np.uint8)])

    grid = arr.reshape(height, width) * 255
    img = Image.fromarray(grid.astype(np.uint8), mode='L')
    img = img.resize((width * scale, height * scale), Image.NEAREST)  # blok tegas
    img.save(path)
    print(f"Grid {height}x{width}, padding {pad} bit, disimpan: {path}")
    return img, (height, width, pad)

if __name__ == "__main__":
    # uji
    name = "Made Krisna Kusuma Wijaya"
    payload = build_payload(name)
    print(f"Jumlah karakter : {len(name)}")
    print(f"Header          : 16 bit")
    print(f"Pesan           : {len(name)*8} bit")
    print(f"Total payload   : {len(payload)} bit")   # 16 + 200 = 216

    msg_bits = text_to_bits(name)                                 # 200 bit (tanpa header)

    # (a) Seluruh payload, bentuk mendekati persegi -> 15x15 (padding 9 bit)
    bits_to_image(payload, path="payload_full.png")

    # (b) Hanya pesan, lebar 8 -> 25x8: tiap BARIS = satu karakter (8 bit)
    #     ini paling interpretable: 25 baris = 25 karakter nama
    bits_to_image(msg_bits, width=8, scale=20, path="payload_pesan.png")