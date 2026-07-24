import json
import os
from deidentifier import load_nlp_pipeline, scrub_regex, mask_transformer_entities

def main():
    #1. Ingest
    clinical_note = """
    Patient John Doe, DOB 05/14/1982, was admitted to Boston General Hospital on 10-12-2023. 
    Contact phone: (555) 123-4567. SSN: 999-00-1111. 
    Dr. Sarah Smith prescribed 50mg of Metoprolol for his hypertension.
    """
    
    print("Starting De-Identification Pipeline...")
    
    #2. Load the model once (doing this outside a loop is crucial for performance)
    deid_pipe = load_nlp_pipeline()
    
    #3. Phase 1: Regex
    regex_scrubbed = scrub_regex(clinical_note)
    
    #4. Phase 2: NLP Masking
    fully_scrubbed = mask_transformer_entities(regex_scrubbed, deid_pipe)
    
    print("\n--- Original Note ---")
    print(clinical_note.strip())
    
    print("\n--- Scrubbed Note ---")
    print(fully_scrubbed.strip())
    
    #5. Export
    #Ensure the data directory exists
    os.makedirs("data", exist_ok=True)
    
    safe_payload = {
        "record_id": "anon_001",
        "scrubbed_text": fully_scrubbed.strip(),
        "clinical_flags": ["hypertension"] 
    }

    output_path = "data/safe_harbor_data.json"
    with open(output_path, "w") as f:
        json.dump(safe_payload, f, indent=4)
        
    print(f"\nSuccess! Scrubbed data saved to {output_path}")

if __name__ == "__main__":
    main()