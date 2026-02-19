import os
import io
import json
import time
import pdfplumber
from docx import Document
from PIL import Image
import pytesseract
from langdetect import detect
from tqdm import tqdm

def read_txt(path):
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        return f.read()

def read_docx(path):
    doc = Document(path)
    parts = []
    for p in doc.paragraphs:
        parts.append(p.text)
    return '\n'.join(parts)

def read_pdf(path):
    text_parts = []
    try:
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    text_parts.append(text)
    except Exception:
        return ''
    return '\n'.join(text_parts)

def ocr_image(path):
    img = Image.open(path)
    return pytesseract.image_to_string(img)

def detect_language(text):
    try:
        return detect(text)
    except Exception:
        return 'unknown'

def normalize_text(text):
    # Basic cleaning: normalize whitespace
    return '\n'.join([line.strip() for line in text.splitlines() if line.strip()])

def chunk_text(text, chunk_size=1000, overlap=200):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+chunk_size]
        chunks.append(' '.join(chunk))
        i += chunk_size - overlap
    return chunks

def save_jsonl(items, path):
    with open(path, 'w', encoding='utf-8') as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
