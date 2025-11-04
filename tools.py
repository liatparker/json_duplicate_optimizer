import json
import os
import re
import pandas as pd
from collections import defaultdict
from langchain.tools import Tool

def normalize_text(text: str) -> str:
    """Normalize text for comparison."""
    return ''.join(ch.lower() for ch in (text or '')).strip()

def fix_medical_abbreviations(text: str) -> str:
    """Fix common medical abbreviation issues."""
    text = re.sub(r'Dr;', 'Dr.', text)
    text = re.sub(r'MD;', 'MD.', text)
    text = re.sub(r'PT;', 'PT.', text)
    text = re.sub(r'RN;', 'RN.', text)
    return text

def split_into_sentences(text: str) -> list:
    """Split text into sentences, handling medical abbreviations and decimal numbers properly."""
    if not text:
        return []
    
    text = fix_medical_abbreviations(text)
    sentences = []
    
    if ';' in text:
        sentences.extend([s.strip() for s in text.split(';') if s.strip()])
    else:
        parts = re.split(r'\.(?!\d)', text)
        sentences.extend([s.strip() for s in parts if s.strip()])
    
    return sentences

def calculate_sentence_similarity(sent1: str, sent2: str) -> float:
    """Calculate semantic similarity between two sentences."""
    def extract_tokens(text: str) -> set:
        return set((text or '').lower().replace(';', ' ').replace(',', ' ').split())
    
    tokens1 = extract_tokens(sent1)
    tokens2 = extract_tokens(sent2)
    
    if not tokens1 or not tokens2:
        return 0.0
    
    overlap = len(tokens1 & tokens2)
    return overlap / max(len(tokens1), len(tokens2))

def calculate_semantic_similarity(item1: dict, item2: dict) -> float:
    """Calculate semantic similarity between two items based on summary and data."""
    def extract_tokens(text: str) -> set:
        return set((text or '').lower().replace(';', ' ').replace(',', ' ').split())
    
    text1 = ' '.join([item1.get('summary', ''), item1.get('data', '')])
    text2 = ' '.join([item2.get('summary', ''), item2.get('data', '')])
    
    tokens1 = extract_tokens(text1)
    tokens2 = extract_tokens(text2)
    
    if not tokens1 or not tokens2:
        return 0.0
    
    overlap = len(tokens1 & tokens2)
    return overlap / max(len(tokens1), len(tokens2))

def is_semantic_duplicate(sent1: str, sent2: str) -> bool:
    """Check if two sentences are semantic duplicates using generic semantic analysis."""
    if not sent1 or not sent2:
        return False
    
    # Normalize both sentences
    sent1_norm = normalize_text(sent1)
    sent2_norm = normalize_text(sent2)
    
    # Exact match after normalization
    if sent1_norm == sent2_norm:
        return True
    
    # Check for partial matches (one sentence contains the other)
    if sent1_norm in sent2_norm or sent2_norm in sent1_norm:
        return True
    
    # Generic semantic similarity check
    similarity = calculate_sentence_similarity(sent1, sent2)
    if similarity >= 0.4:  # Balanced threshold
        return True
    
    # Check for repeated phrases with generic approach
    sent1_lower = sent1.lower()
    sent2_lower = sent2.lower()
    
    # Extract key phrases and check for overlap (generic approach)
    def extract_key_phrases(text):
        # Generic stop words that are common across domains
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'patient', 'reported', 'dr', 'doctor', 'results', 'findings', 'shows', 'demonstrates', 'reveals', 'indicates', 'notes', 'observed', 'noted'}
        words = re.findall(r'\b\w+\b', text.lower())
        return [w for w in words if w not in common_words and len(w) > 2]
    
    phrases1 = extract_key_phrases(sent1)
    phrases2 = extract_key_phrases(sent2)
    
    if phrases1 and phrases2:
        overlap_ratio = len(set(phrases1) & set(phrases2)) / min(len(phrases1), len(phrases2))
        if overlap_ratio >= 0.5:  # Higher threshold for generic approach
            return True
    
    # Check for billing amount duplicates (generic pattern)
    if 'bill amount' in sent1_lower and 'bill amount' in sent2_lower:
        amount1 = re.findall(r'\$[\d,]+\.?\d*', sent1)
        amount2 = re.findall(r'\$[\d,]+\.?\d*', sent2)
        if amount1 and amount2 and amount1[0] == amount2[0]:
            return True
    
    # Generic content similarity check
    if len(sent1) > 15 and len(sent2) > 15:  # Only for substantial sentences
        # Check if sentences discuss similar concepts
        if calculate_sentence_similarity(sent1, sent2) >= 0.4:
            # Additional check: if they share significant vocabulary
            words1 = set(re.findall(r'\b\w+\b', sent1.lower()))
            words2 = set(re.findall(r'\b\w+\b', sent2.lower()))
            if len(words1 & words2) / min(len(words1), len(words2)) >= 0.5:
                return True
    
    # Check for repeated concepts (generic approach)
    # Look for sentences that convey the same information but with different wording
    if similarity >= 0.3:
        # Check if both sentences contain similar key information
        key_info1 = set(re.findall(r'\b\w{4,}\b', sent1.lower()))  # Words of 4+ characters
        key_info2 = set(re.findall(r'\b\w{4,}\b', sent2.lower()))
        if len(key_info1 & key_info2) / min(len(key_info1), len(key_info2)) >= 0.4:
            return True
    
    return False

def merge_text_fields(items: list, field: str) -> str:
    """Merge text fields with semantic deduplication."""
    all_sentences = []
    
    # Collect all sentences from all items
    for item in items:
        text = (item.get(field) or '').strip()
        sentences = split_into_sentences(text)
        all_sentences.extend(sentences)
    
    # Remove semantic duplicates
    unique_sentences = []
    for sentence in all_sentences:
        if not sentence:
            continue
            
        # Check if this sentence is semantically similar to any existing sentence
        is_duplicate = False
        for existing_sentence in unique_sentences:
            if is_semantic_duplicate(sentence, existing_sentence):
                is_duplicate = True
                break
        
        if not is_duplicate:
            unique_sentences.append(sentence)
    
    # Join sentences and fix any remaining abbreviation issues
    result = '; '.join(unique_sentences)
    return fix_medical_abbreviations(result)

def normalize_provider_name(name: str) -> str:
    """Normalize a single provider name for consistent comparison."""
    name = name.lower()
    name = re.sub(r'\b(pt|md|rn|emt)\b', '', name) # Remove common titles
    name = re.sub(r'[,.;]', '', name) # Remove punctuation
    name = re.sub(r'\s+', ' ', name).strip() # Normalize whitespace
    return name

def extract_provider_names(provider_text: str) -> set:
    """Extract and normalize individual provider names from a provider string."""
    if not provider_text:
        return set()
    
    # Split by common separators, handling "and" and "&"
    split_names = re.split(r',| and | & ', provider_text)
    
    normalized_names = set()
    for name in split_names:
        name = name.strip()
        if name:
            normalized_names.add(normalize_provider_name(name))
    return normalized_names

def normalize_medical_org(org_name: str) -> str:
    """Normalize medical organization name for consistent comparison."""
    if not org_name:
        return ""
    org_name = org_name.lower()
    org_name = re.sub(r'[.,;\'"-]', '', org_name) # Remove punctuation
    org_name = re.sub(r'\s+', ' ', org_name).strip() # Normalize whitespace
    return org_name

def providers_overlap(provider1_str: str, provider2_str: str) -> bool:
    """Check for overlap between two provider strings after normalization."""
    if not provider1_str and not provider2_str:
        return True # Both missing, consider them overlapping for merge purposes
    if not provider1_str or not provider2_str:
        return False # One is missing, the other is not

    norm_provider1 = normalize_provider_name(provider1_str)
    norm_provider2 = normalize_provider_name(provider2_str)

    # Check for exact match of normalized full strings
    if norm_provider1 == norm_provider2:
        return True

    # Check for containment of one normalized full string within the other
    if norm_provider1 in norm_provider2 or norm_provider2 in norm_provider1:
        return True

    # Extract individual names and check for overlap
    names1 = extract_provider_names(provider1_str)
    names2 = extract_provider_names(provider2_str)

    if names1 and names2:
        # Check if any name from one set is contained in any name from the other set
        for n1 in names1:
            for n2 in names2:
                if n1 in n2 or n2 in n1:
                    return True
        
        # Check for significant overlap in individual names
        if len(names1 & names2) > 0:
            return True
    
    return False

def should_merge_items(item1: dict, item2: dict) -> bool:
    """HYBRID MERGE LOGIC: Determine if two items should be merged based on hybrid criteria."""
    
    # Normalize medical organizations for comparison
    norm_medical_org1 = normalize_medical_org(item1.get('medicalOrg', ''))
    norm_medical_org2 = normalize_medical_org(item2.get('medicalOrg', ''))

    # 1. PRIMARY CRITERIA: Same date + same medicalOrg + same careProvider (exact match after normalization)
    if (item1.get('date') == item2.get('date') and 
        norm_medical_org1 == norm_medical_org2 and
        providers_overlap(item1.get('careProvider', ''), item2.get('careProvider', ''))):
        return True
    
    # 2. SECONDARY CRITERIA: Same date + same medicalOrg + careProvider contained/semantic
    if (item1.get('date') == item2.get('date') and 
        norm_medical_org1 == norm_medical_org2):
        
        provider1 = item1.get('careProvider', '')
        provider2 = item2.get('careProvider', '')
        
        # Check for semantic similarity in provider roles if providers_overlap didn't catch it
        if providers_overlap(provider1, provider2):
            return True
        
        # Check for related incident (medical + billing) if providers are different but roles are related
        if (('billing' in provider1.lower() and ('dr' in provider2.lower() or 'emt' in provider2.lower() or 'pt' in provider2.lower())) or \
            ('billing' in provider2.lower() and ('dr' in provider1.lower() or 'emt' in provider1.lower() or 'pt' in provider1.lower()))):
            return True
        
        # If one provider is missing, use semantic similarity of content
        if not provider1 or not provider2:
            semantic_sim = calculate_semantic_similarity(item1, item2)
            if semantic_sim >= 0.3:  # Semantic similarity threshold
                return True
    
    # 3. FALLBACK CRITERIA: Same date + Missing medical provider/org → use semantic similarity
    if (item1.get('date') == item2.get('date') and 
        (not item1.get('careProvider') or not item2.get('careProvider') or
         not item1.get('medicalOrg') or not item2.get('medicalOrg'))):
        
        semantic_sim = calculate_semantic_similarity(item1, item2)
        if semantic_sim >= 0.4:  # Higher threshold for fallback
            return True
    
    return False

def get_merge_criteria(item1: dict, item2: dict) -> str:
    """Get the criteria used for merging two items."""
    # Normalize medical organizations for comparison
    norm_medical_org1 = normalize_medical_org(item1.get('medicalOrg', ''))
    norm_medical_org2 = normalize_medical_org(item2.get('medicalOrg', ''))

    # Primary criteria
    if (item1.get('date') == item2.get('date') and 
        norm_medical_org1 == norm_medical_org2 and
        providers_overlap(item1.get('careProvider', ''), item2.get('careProvider', ''))):
        return "same date + medicalOrg + careProvider (overlap/exact)"
    
    # Secondary criteria
    if (item1.get('date') == item2.get('date') and 
        norm_medical_org1 == norm_medical_org2):
        
        provider1 = item1.get('careProvider', '')
        provider2 = item2.get('careProvider', '')
        
        if providers_overlap(provider1, provider2):
            return "same date + medicalOrg + careProvider (overlap/semantic)"
        
        if (('billing' in provider1.lower() and ('dr' in provider2.lower() or 'emt' in provider2.lower() or 'pt' in provider2.lower())) or \
            ('billing' in provider2.lower() and ('dr' in provider1.lower() or 'emt' in provider1.lower() or 'pt' in provider1.lower()))):
            return "same date + medicalOrg + related incident (medical + billing)"
        
        if not provider1 or not provider2:
            return "same date + medicalOrg + semantic similarity (missing provider)"
    
    # Fallback criteria
    if (item1.get('date') == item2.get('date') and 
        (not item1.get('careProvider') or not item2.get('careProvider') or
         not item1.get('medicalOrg') or not item2.get('medicalOrg'))):
        return "same date + semantic similarity (missing provider/org)"
    
    return "no merge criteria met"

def sort_items_chronologically(items: list) -> list:
    """Sort items chronologically by date."""
    def parse_date(date_str):
        try:
            if not date_str:
                return None
            if '-' in date_str and len(date_str.split('-')) == 3:
                month, day, year = date_str.split('-')
                return (int(year), int(month), int(day))
            return None
        except:
            return None
    
    return sorted(items, key=lambda x: parse_date(x.get('date', '')) or (9999, 12, 31))

def parse_and_merge_semantic_with_traceability(input_file: str = "input.json", output_file: str = "merged_output.json", evaluation_file: str = "evaluation_report.json", comparison_file: str = "comparison_dataframe.csv") -> str:
    """HYBRID MERGE LOGIC: Parse and merge semantic duplicates with hybrid criteria."""
    
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    for i, item in enumerate(data):
        item['serial_number'] = f"O{i+1:03d}"
    
    groups = defaultdict(list)
    for item in data:
        key = (item.get('date', ''), normalize_medical_org(item.get('medicalOrg', '')))
        groups[key].append(item)
    
    merged_items = []
    comparison_data = []
    
    for group_key, items in groups.items():
        if len(items) == 1:
            item = items[0].copy()
            item['merged_serial'] = item['serial_number']
            item['source_serials'] = [item['serial_number']]
            item['merge_reason'] = 'no merge'
            merged_items.append(item)
            
            comparison_data.append({
                'original_serial': item['serial_number'],
                'merged_serial': item['merged_serial'],
                'original_name': item.get('name', ''),
                'original_date': item.get('date', ''),
                'merged_name': item.get('name', ''),
                'merged_date': item.get('date', ''),
                'merge_criteria': 'no merge',
                'items_merged': 1,
                'change_type': 'unchanged'
            })
        else:
            merged_group = []
            remaining_items = items.copy()
            
            while remaining_items:
                current_item = remaining_items.pop(0)
                merged_with = [current_item]
                
                items_to_remove = []
                for other_item in remaining_items:
                    if should_merge_items(current_item, other_item):
                        merged_with.append(other_item)
                        items_to_remove.append(other_item)
                
                for item in items_to_remove:
                    remaining_items.remove(item)
                
                if len(merged_with) > 1:
                    merged_item = {
                        'name': merged_with[0].get('name', ''),
                        'date': merged_with[0].get('date', ''),
                        'type': merged_with[0].get('type', ''),
                        'medicalOrg': merged_with[0].get('medicalOrg', ''),
                        'careProvider': merged_with[0].get('careProvider', ''),
                        'summary': merge_text_fields(merged_with, 'summary'),
                        'data': merge_text_fields(merged_with, 'data'),
                        'serial_number': merged_with[0]['serial_number'],
                        'merged_serial': f"{merged_with[0]['serial_number']}m",
                        'source_serials': [item['serial_number'] for item in merged_with],
                        'merge_reason': f"merged: {get_merge_criteria(merged_with[0], merged_with[1])}"
                    }
                    merged_group.append(merged_item)
                    
                    comparison_data.append({
                        'original_serial': ', '.join([item['serial_number'] for item in merged_with]),
                        'merged_serial': merged_item['merged_serial'],
                        'original_name': ', '.join([item.get('name', '') for item in merged_with]),
                        'original_date': merged_with[0].get('date', ''),
                        'merged_name': merged_item.get('name', ''),
                        'merged_date': merged_item.get('date', ''),
                        'merge_criteria': merged_item['merge_reason'],
                        'items_merged': len(merged_with),
                        'change_type': 'merged'
                    })
                else:
                    item = merged_with[0].copy()
                    item['merged_serial'] = item['serial_number']
                    item['source_serials'] = [item['serial_number']]
                    item['merge_reason'] = 'no merge'
                    merged_group.append(item)
                    
                    comparison_data.append({
                        'original_serial': item['serial_number'],
                        'merged_serial': item['merged_serial'],
                        'original_name': item.get('name', ''),
                        'original_date': item.get('date', ''),
                        'merged_name': item.get('name', ''),
                        'merged_date': item.get('date', ''),
                        'merge_criteria': 'no merge',
                        'items_merged': 1,
                        'change_type': 'unchanged'
                    })
            
            merged_items.extend(merged_group)
    
    # Sort merged items chronologically
    merged_items = sort_items_chronologically(merged_items)
    
    # Create output structure
    output = {
        'items': merged_items
    }
    
    # Save merged output
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    
    # Create evaluation report
    evaluation_report = {
        'basic_statistics': {
            'original_count': len(data),
            'merged_count': len(merged_items),
            'reduction_percentage': ((len(data) - len(merged_items)) / len(data) * 100) if len(data) > 0 else 0
        },
        'data_quality_metrics': {
            'items_with_dates': len([item for item in merged_items if item.get('date')]),
            'items_with_care_providers': len([item for item in merged_items if item.get('careProvider')]),
            'items_with_medical_orgs': len([item for item in merged_items if item.get('medicalOrg')]),
            'merge_reasons': list(set([item.get('merge_reason', '') for item in merged_items]))
        },
        'potential_issues': {
            'missing_dates': len([item for item in merged_items if not item.get('date')]),
            'missing_care_providers': len([item for item in merged_items if not item.get('careProvider')]),
            'missing_medical_orgs': len([item for item in merged_items if not item.get('medicalOrg')])
        }
    }
    
    # Save evaluation report
    with open(evaluation_file, 'w') as f:
        json.dump(evaluation_report, f, indent=2)
    
    # Create comparison DataFrame
    df = pd.DataFrame(comparison_data)
    df.to_csv(comparison_file, index=False)
    
    return f"Semantic deduplication merge logic completed. Output: {output_file}, Evaluation: {evaluation_file}, Comparison: {comparison_file}"

# Define the tool
parse_and_merge_semantic_with_traceability_tool = Tool(
    name="parse_and_merge_semantic_with_traceability",
    description="Parse and merge semantic duplicates with hybrid criteria, using generic semantic deduplication",
    func=parse_and_merge_semantic_with_traceability
)
