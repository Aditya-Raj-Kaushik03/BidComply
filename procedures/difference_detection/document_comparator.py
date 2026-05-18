# document_comparator.py
import os
import csv
import sys
import logging

from procedures.difference_detection.ingest_and_chunk import auto_read, normalize_text, chunk_text
from procedures.difference_detection.syntactic_diff import syntactic_scores
from procedures.difference_detection.semantic_diff import get_embedding, SimpleFaissIndex
from procedures.difference_detection.hybrid_scorer import combine_scores
from procedures.app_config import config

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it

logger = logging.getLogger(__name__)

# Tuning thresholds (from config)
SEMANTIC_THRESHOLD = float(os.getenv("SEMANTIC_THRESHOLD", "0.82"))
SYNTACTIC_THRESHOLD = float(os.getenv("SYNTACTIC_THRESHOLD", "0.90"))

def build_index_from_docs(doc_paths):
    # read + chunk + embed + add to FAISS
    chunks = []
    print(f"Ingesting {len(doc_paths)} documents for Set B (Sources)...")
    for p in doc_paths:
        try:
            text = auto_read(p)
            if not text:
                print(f"Skipping empty or unreadable file: {p}")
                continue
            text_n = normalize_text(text)
            doc_chunks = chunk_text(text_n, max_words=200, overlap_words=30)
            for i, ch in enumerate(doc_chunks):
                chunks.append({
                    "doc_path": p,
                    "chunk_id": f"{os.path.basename(p)}::chunk_{i}",
                    "text": ch
                })
        except Exception as e:
            print(f"Error processing {p}: {e}")

    if not chunks:
        return None, []
        
    print(f"Total chunks to embed: {len(chunks)}")
    
    # get one embedding to know dim
    try:
        example_emb = get_embedding(chunks[0]["text"])
    except Exception as e:
        print(f"Failed to get initial embedding: {e}")
        return None, []
        
    dim = len(example_emb)
    index = SimpleFaissIndex(dim=dim)
    
    for c in tqdm(chunks, desc="Embedding chunks"):
        try:
            emb = get_embedding(c["text"])
            index.add(emb, {"doc_path": c["doc_path"], "chunk_id": c["chunk_id"], "text_snippet": c["text"][:400]})
        except Exception as e:
            print(f"Error embedding chunk {c['chunk_id']}: {e}")
            
    return index, chunks

def compare_two_sets(index_a, chunks_a, index_b, chunks_b, top_k=5, out_csv="suspicious_pairs.csv"):
    # For each chunk in A, search nearest neighbors in B and compute full evidence
    rows = []
    if not index_b:
        print("Index B is empty, cannot compare.")
        return []
        
    print(f"Comparing {len(chunks_a)} chunks from Set A against Index B...")
    
    for a in tqdm(chunks_a, desc="Comparing A->B"):
        try:
            # We construct embedding for A's chunk to query B's index
            emb_a = get_embedding(a["text"]) 
            results = index_b.search(emb_a, k=top_k)
            
            for score, meta, idx in results:
                sem = float(score)
                # Optimization: skip if semantic score is too low to matter
                if sem < 0.6: 
                    continue
                    
                b_text = meta["text_snippet"]
                syn_info = syntactic_scores(a["text"], meta["text_snippet"])
                syn = syn_info["syntactic_score"]
                
                # metadata checks placeholder 
                metadata_issues = {"author_mismatch": False, "logo_mismatch": False, "contact_mismatch": False}
                
                hybrid = combine_scores(syn, sem, metadata_issues)
                
                # Only save if there's some significance
                if hybrid["final_score"] < 0.5:
                    continue
                    
                rows.append({
                    "a_doc": a["doc_path"],
                    "a_chunk_id": a["chunk_id"],
                    "a_snippet": a["text"][:300],
                    "b_doc": meta["doc_path"],
                    "b_chunk_id": meta["chunk_id"],
                    "b_snippet": meta["text_snippet"][:300],
                    "syntactic_score": round(syn, 4),
                    "semantic_score": round(sem, 4),
                    "final_score": round(hybrid["final_score"], 4),
                    "verdict": hybrid["verdict"]
                })
        except Exception as e:
            print(f"Error comparing chunk {a.get('chunk_id')}: {e}")

    # write CSV
    try:
        keys = ["a_doc","a_chunk_id","a_snippet","b_doc","b_chunk_id","b_snippet","syntactic_score","semantic_score","final_score","verdict"]
        with open(out_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in rows:
                writer.writerow(r)
        print(f"Wrote {len(rows)} rows to {out_csv}")
    except Exception as e:
        print(f"Error writing CSV: {e}")
        
    return rows

if __name__ == "__main__":
    # Example usage: python run_compare.py vendor_dir/ public_dir/
    if len(sys.argv) < 3:
        print("Usage: python run_compare.py <vendor_doc_paths_comma_sep> <public_doc_paths_comma_sep>")
        print("Example: python run_compare.py doc1.docx,doc2.pdf doc3.docx")
        sys.exit(1)
        
    a_inputs = sys.argv[1].split(',')
    b_inputs = sys.argv[2].split(',')

    # Resolve paths (simple expansion not implemented, assuming direct file paths)
    a_paths = [p.strip() for p in a_inputs if p.strip()]
    b_paths = [p.strip() for p in b_inputs if p.strip()]
    
    # Check if files exist
    a_paths = [p for p in a_paths if os.path.exists(p)]
    b_paths = [p for p in b_paths if os.path.exists(p)]
    
    if not a_paths or not b_paths:
        print("Error: Could not find one or more input files.")
        sys.exit(1)

    print("Building index for set B (sources/public).")
    index_b, chunks_b = build_index_from_docs(b_paths)

    print("Building chunk list for set A (vendor).")
    chunks_a = []
    for p in a_paths:
        try:
            text = auto_read(p)
            if not text:
                continue
            text_n = normalize_text(text)
            for i, ch in enumerate(chunk_text(text_n)):
                chunks_a.append({"doc_path": p, "chunk_id": f"{os.path.basename(p)}::chunk_{i}", "text": ch})
        except Exception as e:
            print(f"Error reading {p}: {e}")

    if index_b and chunks_a:
        results = compare_two_sets(None, chunks_a, index_b, chunks_b, top_k=5, out_csv="suspicious_pairs.csv")
    else:
        print("Nothing to compare.")
