#!/usr/bin/env python3
"""
comprehensive_merge_comparison_report.py

Comprehensive comparison report for merged items vs their originals.
Shows all metrics: word count, ROUGE, BERT, TF-IDF with differences.
Exports to CSV and prints detailed report.
"""

import json
import pandas as pd
import numpy as np
from collections import defaultdict
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import evaluate
from datetime import datetime

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_data():
    """Load the merged output and original input data."""
    with open('merged_output.json', 'r') as f:
        merged_data = json.load(f)
    
    with open('input.json', 'r') as f:
        original_data = json.load(f)
    
    return merged_data, original_data

def calculate_word_count(text):
    """Calculate word count of text."""
    if not text:
        return 0
    return len(re.findall(r'\b\w+\b', text))

def calculate_char_count(text):
    """Calculate character count (excluding spaces)."""
    if not text:
        return 0
    return len(text.replace(' ', ''))

def calculate_token_count(text):
    """Calculate token count (space-separated)."""
    if not text:
        return 0
    return len(text.split())

def calculate_rouge_scores(reference, candidate):
    """Calculate ROUGE scores (precision, recall, F1)."""
    try:
        rouge = evaluate.load("rouge")
        scores = rouge.compute(
            predictions=[candidate], 
            references=[reference],
            use_aggregator=False
        )
        return {
            'rouge1_precision': scores['rouge1'][0] if scores.get('rouge1') else 0,
            'rouge1_recall': scores['rouge1'][0] if scores.get('rouge1') else 0,
            'rouge1_f1': scores['rouge1'][0] if scores.get('rouge1') else 0,
            'rouge2_precision': scores['rouge2'][0] if scores.get('rouge2') else 0,
            'rouge2_recall': scores['rouge2'][0] if scores.get('rouge2') else 0,
            'rouge2_f1': scores['rouge2'][0] if scores.get('rouge2') else 0,
            'rougeL_precision': scores['rougeL'][0] if scores.get('rougeL') else 0,
            'rougeL_recall': scores['rougeL'][0] if scores.get('rougeL') else 0,
            'rougeL_f1': scores['rougeL'][0] if scores.get('rougeL') else 0,
        }
    except Exception as e:
        print(f"  ⚠️  ROUGE calculation error: {e}")
        return {
            'rouge1_precision': 0, 'rouge1_recall': 0, 'rouge1_f1': 0,
            'rouge2_precision': 0, 'rouge2_recall': 0, 'rouge2_f1': 0,
            'rougeL_precision': 0, 'rougeL_recall': 0, 'rougeL_f1': 0
        }

def calculate_bert_similarity(text1, text2, model):
    """Calculate BERT semantic similarity."""
    try:
        if not text1 or not text2:
            return 0.0
        embeddings1 = model.encode([text1])
        embeddings2 = model.encode([text2])
        similarity = cosine_similarity(embeddings1, embeddings2)[0][0]
        return float(similarity)
    except Exception as e:
        print(f"  ⚠️  BERT calculation error: {e}")
        return 0.0

def calculate_tfidf_similarity(text1, text2):
    """Calculate TF-IDF cosine similarity."""
    try:
        if not text1 or not text2:
            return 0.0
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return float(similarity)
    except Exception as e:
        print(f"  ⚠️  TF-IDF calculation error: {e}")
        return 0.0

def find_original_items_by_traceability(merged_item, original_data):
    """Find original items using traceability information (source_serials)."""
    source_serials = merged_item.get('source_serials', [])
    original_items = []
    
    # Create a mapping of original items by their position
    for i, orig_item in enumerate(original_data):
        serial = f"O{str(i+1).zfill(3)}"
        if serial in source_serials:
            original_items.append(orig_item)
    
    return original_items

# ============================================================
# MAIN ANALYSIS FUNCTION
# ============================================================

def analyze_comprehensive_metrics():
    """
    Comprehensive analysis comparing merged items with their originals.
    Returns DataFrame with all metrics and prints detailed report.
    """
    print("="*80)
    print("📊 COMPREHENSIVE MERGE COMPARISON REPORT")
    print("="*80)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Load data
    print("📖 Loading data...")
    merged_data, original_data = load_data()
    print(f"  ✅ Loaded {len(merged_data['items'])} merged items")
    print(f"  ✅ Loaded {len(original_data)} original items\n")
    
    # Load BERT model once
    print("🤖 Loading BERT model...")
    bert_model = SentenceTransformer('all-MiniLM-L6-v2')
    print("  ✅ Model loaded\n")
    
    analysis_results = []
    merged_count = 0
    
    print("="*80)
    print("🔍 ANALYZING MERGED ITEMS")
    print("="*80 + "\n")
    
    for idx, merged_item in enumerate(merged_data['items'], 1):
        source_serials = merged_item.get('source_serials', [])
        
        # Skip single items (no merge occurred)
        if len(source_serials) <= 1:
            continue
        
        merged_count += 1
        
        print(f"📋 Merge Case #{merged_count}: {merged_item.get('name', 'Unknown')}")
        print(f"   Serial: {merged_item.get('merged_serial', 'N/A')}")
        print(f"   Source Serials: {', '.join(source_serials)}")
        print(f"   Date: {merged_item.get('date', 'N/A')}")
        
        # Find original items
        original_items = find_original_items_by_traceability(merged_item, original_data)
        
        if len(original_items) < 2:
            print(f"   ⚠️  Warning: Could not find enough original items (found {len(original_items)})\n")
            continue
        
        print(f"   ✅ Found {len(original_items)} original items")
        
        # Concatenate original texts
        original_summary = ' '.join([item.get('summary', '') for item in original_items])
        original_data_text = ' '.join([item.get('data', '') for item in original_items])
        original_combined = f"{original_summary} {original_data_text}".strip()
        
        # Get merged texts
        merged_summary = merged_item.get('summary', '')
        merged_data_text = merged_item.get('data', '')
        merged_combined = f"{merged_summary} {merged_data_text}".strip()
        
        # ========== COUNT METRICS ==========
        print("\n   📊 COUNT METRICS:")
        
        orig_words = calculate_word_count(original_combined)
        merged_words = calculate_word_count(merged_combined)
        word_reduction = orig_words - merged_words
        word_reduction_pct = (word_reduction / orig_words * 100) if orig_words > 0 else 0
        
        print(f"      Words:      {orig_words:>6} → {merged_words:>6} (Δ {word_reduction:>5}, {word_reduction_pct:>6.2f}%)")
        
        orig_chars = calculate_char_count(original_combined)
        merged_chars = calculate_char_count(merged_combined)
        char_reduction = orig_chars - merged_chars
        char_reduction_pct = (char_reduction / orig_chars * 100) if orig_chars > 0 else 0
        
        print(f"      Chars:      {orig_chars:>6} → {merged_chars:>6} (Δ {char_reduction:>5}, {char_reduction_pct:>6.2f}%)")
        
        orig_tokens = calculate_token_count(original_combined)
        merged_tokens = calculate_token_count(merged_combined)
        token_reduction = orig_tokens - merged_tokens
        token_reduction_pct = (token_reduction / orig_tokens * 100) if orig_tokens > 0 else 0
        
        print(f"      Tokens:     {orig_tokens:>6} → {merged_tokens:>6} (Δ {token_reduction:>5}, {token_reduction_pct:>6.2f}%)")
        
        # ========== ROUGE SCORES ==========
        print("\n   📈 ROUGE SCORES (how much original content is preserved):")
        rouge_scores = calculate_rouge_scores(original_combined, merged_combined)
        
        print(f"      ROUGE-1:    F1={rouge_scores['rouge1_f1']:.4f}")
        print(f"      ROUGE-2:    F1={rouge_scores['rouge2_f1']:.4f}")
        print(f"      ROUGE-L:    F1={rouge_scores['rougeL_f1']:.4f}")
        
        # ========== SEMANTIC SIMILARITY ==========
        print("\n   🧠 SEMANTIC SIMILARITY (meaning preservation):")
        
        bert_sim = calculate_bert_similarity(original_combined, merged_combined, bert_model)
        print(f"      BERT:       {bert_sim:.4f}")
        
        tfidf_sim = calculate_tfidf_similarity(original_combined, merged_combined)
        print(f"      TF-IDF:     {tfidf_sim:.4f}")
        
        # ========== SUMMARY VS DATA COMPARISON ==========
        print("\n   🔎 FIELD-LEVEL COMPARISON:")
        
        # Summary field
        orig_summary_words = calculate_word_count(original_summary)
        merged_summary_words = calculate_word_count(merged_summary)
        summary_reduction = orig_summary_words - merged_summary_words
        summary_reduction_pct = (summary_reduction / orig_summary_words * 100) if orig_summary_words > 0 else 0
        
        print(f"      Summary:    {orig_summary_words:>6} → {merged_summary_words:>6} words (Δ {summary_reduction:>5}, {summary_reduction_pct:>6.2f}%)")
        
        # Data field
        orig_data_words = calculate_word_count(original_data_text)
        merged_data_words = calculate_word_count(merged_data_text)
        data_reduction = orig_data_words - merged_data_words
        data_reduction_pct = (data_reduction / orig_data_words * 100) if orig_data_words > 0 else 0
        
        print(f"      Data:       {orig_data_words:>6} → {merged_data_words:>6} words (Δ {data_reduction:>5}, {data_reduction_pct:>6.2f}%)")
        
        print("\n" + "-"*80 + "\n")
        
        # Store results for CSV
        result = {
            'merge_case': merged_count,
            'merged_serial': merged_item.get('merged_serial', ''),
            'source_serials': ', '.join(source_serials),
            'name': merged_item.get('name', ''),
            'date': merged_item.get('date', ''),
            'merge_reason': merged_item.get('merge_reason', ''),
            'num_originals': len(original_items),
            
            # Word counts
            'orig_words_total': orig_words,
            'merged_words_total': merged_words,
            'word_reduction': word_reduction,
            'word_reduction_pct': word_reduction_pct,
            
            # Character counts
            'orig_chars_total': orig_chars,
            'merged_chars_total': merged_chars,
            'char_reduction': char_reduction,
            'char_reduction_pct': char_reduction_pct,
            
            # Token counts
            'orig_tokens_total': orig_tokens,
            'merged_tokens_total': merged_tokens,
            'token_reduction': token_reduction,
            'token_reduction_pct': token_reduction_pct,
            
            # ROUGE scores
            'rouge1_f1': rouge_scores['rouge1_f1'],
            'rouge2_f1': rouge_scores['rouge2_f1'],
            'rougeL_f1': rouge_scores['rougeL_f1'],
            
            # Semantic similarity
            'bert_similarity': bert_sim,
            'tfidf_similarity': tfidf_sim,
            
            # Field-level
            'orig_summary_words': orig_summary_words,
            'merged_summary_words': merged_summary_words,
            'summary_reduction': summary_reduction,
            'summary_reduction_pct': summary_reduction_pct,
            
            'orig_data_words': orig_data_words,
            'merged_data_words': merged_data_words,
            'data_reduction': data_reduction,
            'data_reduction_pct': data_reduction_pct,
        }
        
        analysis_results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(analysis_results)
    
    # Print summary statistics
    print("="*80)
    print("📊 OVERALL STATISTICS")
    print("="*80)
    print(f"\nTotal Merge Cases Analyzed: {len(df)}\n")
    
    if len(df) > 0:
        print("AVERAGE METRICS:")
        print(f"  Word Reduction:        {df['word_reduction_pct'].mean():>6.2f}%")
        print(f"  Character Reduction:   {df['char_reduction_pct'].mean():>6.2f}%")
        print(f"  Token Reduction:       {df['token_reduction_pct'].mean():>6.2f}%")
        print(f"\n  ROUGE-1 F1:            {df['rouge1_f1'].mean():>6.4f}")
        print(f"  ROUGE-2 F1:            {df['rouge2_f1'].mean():>6.4f}")
        print(f"  ROUGE-L F1:            {df['rougeL_f1'].mean():>6.4f}")
        print(f"\n  BERT Similarity:       {df['bert_similarity'].mean():>6.4f}")
        print(f"  TF-IDF Similarity:     {df['tfidf_similarity'].mean():>6.4f}")
        print(f"\n  Summary Reduction:     {df['summary_reduction_pct'].mean():>6.2f}%")
        print(f"  Data Reduction:        {df['data_reduction_pct'].mean():>6.2f}%")
    
    print("\n" + "="*80)
    
    return df

# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Run comprehensive analysis
    results_df = analyze_comprehensive_metrics()
    
    # Save to CSV
    output_file = 'comprehensive_merge_comparison_report.csv'
    results_df.to_csv(output_file, index=False)
    
    print(f"\n✅ Report saved to: {output_file}")
    print(f"   Total rows: {len(results_df)}")
    print(f"   Total columns: {len(results_df.columns)}")
    print("\n" + "="*80)
    print("✨ ANALYSIS COMPLETE!")
    print("="*80 + "\n")