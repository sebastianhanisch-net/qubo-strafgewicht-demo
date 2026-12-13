"""Gibt Kernbotschaft, Gegenlage und die Kennzahlen aus (zum Abgleich mit der README; die Tests prüfen den Wortlaut)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import qsg_texte as TX  # noqa: E402

print(TX.kernbotschaft())
print()
print(TX.gegenlage())
print()
for k, v in TX.kennzahlen().items():
    print(f"{k}: {v}")
print()
for a, z, q in TX.zahlen():
    print(f"| {a} | {z} | `{q}` |")
