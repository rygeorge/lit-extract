#!/usr/bin/env python3
import os
import sys
import argparse
import csv
import time
from pathlib import Path
from datetime import datetime
from utils import read_pdf, read_docx, read_txt, ocr_image, normalize_text, detect_language, chunk_text, save_jsonl


try:
    import requests as _requests
except Exception:
    _requests = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None

SUPPORTED = ('.pdf', '.docx', '.txt', '.png', '.jpg', '.jpeg', '.tiff')

OLLAMA_URL = os.environ.get('OLLAMA_URL', 'http://localhost:11434')
OLLAMA_MODEL = os.environ.get('OLLAMA_MODEL', 'llama3.2')

def summarize_with_ollama(text, short_len=60, long_len=200):
    if _requests is None:
        return None
    try:
        resp_s = _requests.post(f'{OLLAMA_URL}/api/generate', json={
            'model': OLLAMA_MODEL,
            'prompt': f'Provide a short summary (one sentence, ~{short_len} chars) of the following document:\n\n{text[:4000]}',
            'stream': False,
        }, timeout=120)
        resp_l = _requests.post(f'{OLLAMA_URL}/api/generate', json={
            'model': OLLAMA_MODEL,
            'prompt': f'Provide a concise summary (~{long_len} chars) and list 3 tags for the following document:\n\n{text[:8000]}',
            'stream': False,
        }, timeout=120)
        if resp_s.status_code == 200 and resp_l.status_code == 200:
            return resp_s.json()['response'].strip(), resp_l.json()['response'].strip()
        return None
    except Exception:
        return None

def fallback_summary(text, short_sentences=1, long_sentences=5):
    # Very basic extractive fallback: first N sentences
    import re
    sents = re.split(r'(?<=[.!?])\s+', text)
    short = ' '.join(sents[:short_sentences])
    long = ' '.join(sents[:long_sentences])
    return short, long

def generate_embeddings(chunks, model_name='all-MiniLM-L6-v2'):
    if SentenceTransformer is None:
        raise RuntimeError('sentence-transformers not installed or failed to import')
    model = SentenceTransformer(model_name)
    embeddings = model.encode(chunks, show_progress_bar=True)
    return embeddings

def process_file(path: Path, out_text_dir: Path):
    suffix = path.suffix.lower()
    if suffix == '.pdf':
        text = read_pdf(str(path))
    elif suffix == '.docx':
        text = read_docx(str(path))
    elif suffix == '.txt':
        text = read_txt(str(path))
    elif suffix in ('.png', '.jpg', '.jpeg', '.tiff'):
        text = ocr_image(str(path))
    else:
        text = ''
    text = normalize_text(text)
    out_file = out_text_dir / (path.stem + '.txt')
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, 'w', encoding='utf-8') as f:
        f.write(text)
    meta = {
        'filename': str(path.name),
        'path': str(path),
        'size': path.stat().st_size,
        'modified': datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
        'language': detect_language(text) if text else 'unknown',
        'chars': len(text),
    }
    return text, meta

def main():
    parser = argparse.ArgumentParser(description='Process a folder of documents into cleaned text, summaries, and optional embeddings')
    parser.add_argument('--input', '-i', required=True, help='Input folder with documents')
    parser.add_argument('--output', '-o', required=True, help='Output folder to write processed files')
    parser.add_argument('--summarize', action='store_true', help='Produce summaries (uses Ollama if running, else extractive fallback)')
    parser.add_argument('--embeddings', action='store_true', help='Produce embeddings using sentence-transformers')
    parser.add_argument('--limit', '-n', type=int, default=0, help='Only process the first N documents (0 = all)')
    parser.add_argument('--chunk-size', type=int, default=800, help='Chunk size in words')
    parser.add_argument('--chunk-overlap', type=int, default=100, help='Chunk overlap in words')
    args = parser.parse_args()

    in_dir = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    processed_dir = out_dir / 'processed'
    processed_dir.mkdir(parents=True, exist_ok=True)
    embeddings_dir = out_dir / 'embeddings'
    if args.embeddings:
        embeddings_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = out_dir / 'metadata.csv'
    summaries = []
    meta_rows = []

    files = sorted(p for p in in_dir.rglob('*') if p.suffix.lower() in SUPPORTED)
    if args.limit > 0:
        files = files[:args.limit]
        print(f'Limiting to first {args.limit} document(s)')

    for p in files:
        print('Processing', p)
        text, meta = process_file(p, processed_dir)
        if not text:
            print('  warning: no text extracted for', p)
        # Summaries
        short, long = None, None
        if args.summarize:
            res = summarize_with_ollama(text)
            if not res:
                short, long = fallback_summary(text)
            else:
                short, long = res
            summaries.append({'filename': meta['filename'], 'short': short, 'long': long})
        # Chunking + embeddings
        if args.embeddings and text:
            chunks = chunk_text(text, chunk_size=args.chunk_size, overlap=args.chunk_overlap)
            try:
                embs = generate_embeddings(chunks)
            except Exception as e:
                print('  error generating embeddings:', e)
                embs = None
            items = []
            if embs is not None:
                for ci, c in enumerate(chunks):
                    items.append({'filename': meta['filename'], 'chunk_id': ci, 'text': c, 'embedding': embs[ci].tolist()})
                save_jsonl(items, embeddings_dir / (p.stem + '.jsonl'))

        meta_rows.append(meta)

    # Write metadata CSV
    if meta_rows:
        with open(metadata_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['filename', 'path', 'size', 'modified', 'language', 'chars'])
            w.writeheader()
            for r in meta_rows:
                w.writerow(r)

    if summaries:
        summaries_path = out_dir / 'summaries.csv'
        with open(summaries_path, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=['filename', 'short', 'long'])
            w.writeheader()
            for r in summaries:
                w.writerow(r)

    print('Done. Outputs in', out_dir)

if __name__ == '__main__':
    main()
