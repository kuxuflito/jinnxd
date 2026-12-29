"""Public synthetic inputs, independently encrypted by Python cryptography/OpenSSL.
Run from any directory. No external keys or content are accepted.
"""
from pathlib import Path
import hashlib
import struct
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

out = Path(__file__).parent
key = bytes(range(0x10, 0x30))
for version in (2, 3):
    b = bytearray(0x1400)
    b[0x200:0x204] = f'NCA{version}'.encode()
    b[0x206], b[0x207], b[0x220] = 2, 1, 3
    struct.pack_into('<QQiI', b, 0x208, len(b), 0x0102030405060708, 7, 0x12345678)
    for i in range(4):
        struct.pack_into('<ii', b, 0x240 + 16*i, 6+i, 7+i)
        off = 0x400 + 0x200*i
        struct.pack_into('<HBBB', b, off, 2, 1, 1, 1)
        struct.pack_into('<Q', b, off+0x140, 0x0123456789abcdef+i)
        b[0x280+32*i:0x2a0+32*i] = hashlib.sha256(b[off:off+512]).digest()
    if version == 3:
        (out/'decrypted.bin').write_bytes(b)
    for i in range(6):
        sector = 0 if version == 2 and i >= 2 else i
        enc = Cipher(algorithms.AES(key), modes.XTS(sector.to_bytes(16, 'big'))).encryptor()
        b[i*512:(i+1)*512] = enc.update(b[i*512:(i+1)*512]) + enc.finalize()
    (out/f'nca{version}.bin').write_bytes(b)
# Nonzero XTS index detects default little-endian tweak mistakes.
plain = bytes((i*29+7) % 256 for i in range(512))
enc = Cipher(algorithms.AES(key), modes.XTS((0x123456789).to_bytes(16, 'big'))).encryptor()
(out/'xts.bin').write_bytes(enc.update(plain)+enc.finalize())
# A large absolute byte offset exercises carry beyond a 32-bit suffix.
key = bytes(range(16))
offset = (1 << 36) + 15
iv = (0x0123456789abcdef).to_bytes(8,'big') + (offset//16).to_bytes(8,'big')
enc = Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor()
stream = enc.update(bytes(15) + plain[:65])
(out/'ctr.bin').write_bytes(stream[15:])
keys = bytes(range(0x10,0x30)) + bytes(range(16)) + bytes([0x88])*16
enc = Cipher(algorithms.AES(bytes(16)), modes.ECB()).encryptor()
(out/'key-area.bin').write_bytes(enc.update(keys)+enc.finalize())
enc = Cipher(algorithms.AES(bytes(16)), modes.ECB()).encryptor()
(out/'title.bin').write_bytes(enc.update(bytes(range(16)))+enc.finalize())
