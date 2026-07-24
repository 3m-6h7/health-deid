import re
from transformers import pipeline

def load_nlp_pipeline():
    """Initializes and returns the Hugging Face NER pipeline."""
    print("Loading Hugging Face model (this may take a moment)...")
    return pipeline(
        "token-classification", 
        model="obi/deid_roberta_i2b2", 
        aggregation_strategy="simple"
    )

def scrub_regex(text):
    """Deterministic masking for highly structured PHI."""
    #Mask Social Security Numbers
    text = re.sub(r'\d{3}-\d{2}-\d{4}', '[SSN]', text)
    
    #Mask Phone Numbers (various formats)
    text = re.sub(r'\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}', '[PHONE]', text)
    
    #Mask Dates (MM/DD/YYYY or MM-DD-YYYY)
    text = re.sub(r'\d{2}[/-]\d{2}[/-]\d{4}', '[DATE]', text)
    
    return text

def mask_transformer_entities(text, nlp_pipe):
    """Probabilistic masking using the Hugging Face model."""
    #The pipeline predicts the entities
    entities = nlp_pipe(text)
    
    masked_text = text
    
    #Sort in reverse to prevent string index shifting during replacement
    sorted_entities = sorted(entities, key=lambda x: x['start'], reverse=True)
    
    for ent in sorted_entities:
        start = ent['start']
        end = ent['end']
        label = f"[{ent['entity_group']}]" 
        
        #Slice and replace
        masked_text = masked_text[:start] + label + masked_text[end:]
            
    return masked_text