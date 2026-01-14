"""
Prepare PubMedQA and MedMCQA datasets for fine-tuning
"""
import datasets
from datasets import Dataset
import pandas as pd
from typing import Dict, List
import json
import os
import re

def load_pubmedqa():
    """Load PubMedQA dataset with correct config"""
    try:
        dataset = datasets.load_dataset("qiaojin/PubMedQA", "pqa_artificial")
        print(f"PubMedQA loaded: {len(dataset['train'])} training samples")
        return dataset
    except Exception as e:
        print(f"Error loading PubMedQA: {e}")
        return None

def load_medmcqa():
    """Load MedMCQA dataset"""
    try:
        dataset = datasets.load_dataset("openlifescienceai/medmcqa")
        print(f"MedMCQA loaded: {len(dataset['train'])} training samples")
        return dataset
    except Exception as e:
        print(f"Error loading MedMCQA: {e}")
        return None

def clean_text(text):
    """Clean and normalize text data"""
    if text is None:
        return ""
    
    # Handle nested structures
    if isinstance(text, dict):
        if 'contexts' in text:
            contexts = text['contexts']
            if isinstance(contexts, list):
                return ' '.join([str(ctx) for ctx in contexts if ctx])
            else:
                return str(contexts)
        elif 'text' in text:
            return str(text['text'])
        else:
            return ' '.join([str(v) for v in text.values() if v])
    
    if isinstance(text, list):
        return ' '.join([str(item) for item in text if item])
    
    # Convert to string and clean
    text = str(text)
    
    # Remove extra whitespace and normalize
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    
    return text

def format_for_training(dataset: Dataset, dataset_type: str) -> List[Dict]:
    """Format dataset for training"""
    formatted_data = []
    
    if dataset_type == "pubmedqa":
        for item in dataset:
            try:
                context = clean_text(item.get('context', ''))
                question = clean_text(item['question'])
                
                # Handle different answer formats
                if 'long_answer' in item and item['long_answer']:
                    answer = clean_text(item['long_answer'])
                elif 'final_decision' in item and item['final_decision']:
                    answer = clean_text(item['final_decision'])
                else:
                    answer = "Yes"
                
                # Ensure all fields are strings and not empty
                if question and answer and len(question) > 10 and len(answer) > 5:
                    formatted_data.append({
                        'instruction': f"Answer this medical question based on the context: {question}",
                        'input': context,
                        'output': answer
                    })
            except Exception as e:
                continue
    
    elif dataset_type == "medmcqa":
        for item in dataset:
            try:
                question = clean_text(item['question'])
                
                # Check which answer field exists
                if 'correct_answer' in item and item['correct_answer']:
                    correct_answer = clean_text(item['correct_answer'])
                elif 'answer' in item and item['answer']:
                    correct_answer = clean_text(item['answer'])
                else:
                    correct_answer = "A"
                
                # Get options safely
                options = []
                for opt in ['opa', 'opb', 'opc', 'opd']:
                    if opt in item and item[opt]:
                        options.append(clean_text(item[opt]))
                    else:
                        options.append(f"Option {opt[-1].upper()}")
                
                if question and correct_answer and len(question) > 10:
                    formatted_data.append({
                        'instruction': f"Answer this medical multiple choice question: {question}",
                        'input': f"Options: A) {options[0]}, B) {options[1]}, C) {options[2]}, D) {options[3]}",
                        'output': f"Correct answer: {correct_answer}"
                    })
            except Exception as e:
                continue
    
    return formatted_data

def create_unified_dataset():
    """Create unified dataset from both sources"""
    print("Loading PubMedQA...")
    pubmedqa = load_pubmedqa()
    
    print("Loading MedMCQA...")
    medmcqa = load_medmcqa()
    
    if pubmedqa is None and medmcqa is None:
        print("Failed to load both datasets. Please check your internet connection.")
        return None
    
    formatted_data = []
    
    if pubmedqa:
        print("Formatting PubMedQA...")
        pubmedqa_formatted = format_for_training(pubmedqa['train'], "pubmedqa")
        formatted_data.extend(pubmedqa_formatted)
        print(f"Added {len(pubmedqa_formatted)} PubMedQA samples")
    
    if medmcqa:
        print("Formatting MedMCQA...")
        medmcqa_formatted = format_for_training(medmcqa['train'], "medmcqa")
        formatted_data.extend(medmcqa_formatted)
        print(f"Added {len(medmcqa_formatted)} MedMCQA samples")
    
    # Filter out any problematic entries
    print("Cleaning and validating dataset...")
    cleaned_data = []
    for item in formatted_data:
        if (isinstance(item['instruction'], str) and 
            isinstance(item['input'], str) and 
            isinstance(item['output'], str) and
            len(item['instruction']) > 20 and
            len(item['input']) > 5 and
            len(item['output']) > 5 and
            not item['input'].startswith('{') and  # Remove raw dict strings
            not item['input'].startswith('[')):     # Remove raw list strings
            cleaned_data.append(item)
    
    print(f"Cleaned dataset: {len(cleaned_data)} samples (removed {len(formatted_data) - len(cleaned_data)} problematic entries)")
    
    # Create final dataset
    final_dataset = Dataset.from_list(cleaned_data)
    
    # Save processed dataset
    os.makedirs("./data", exist_ok=True)
    final_dataset.save_to_disk("./data/processed_medical_dataset")
    
    print(f"Dataset created successfully with {len(final_dataset)} total samples")
    print(f"Saved to: ./data/processed_medical_dataset")
    
    # Show sample data
    print("\n Sample data:")
    for i, sample in enumerate(final_dataset.select(range(3))):
        print(f"\nSample {i+1}:")
        print(f"Instruction: {sample['instruction']}")
        print(f"Input: {sample['input'][:150]}...")
        print(f"Output: {sample['output']}")
    
    return final_dataset

if __name__ == "__main__":
    print("Medical Dataset Preparation")
    print("=" * 50)
    create_unified_dataset()
