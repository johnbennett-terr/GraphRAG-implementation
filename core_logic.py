# core_logic.py

import json
import tiktoken
import networkx as nx
from networkx import Graph
from cdlib import algorithms
from typing import List
import time  # <--- 1. ADD THIS IMPORT

try:
     from data_types import Object 
except ImportError:
     Object = dict 

# Import your LLM interface and prompts
from llm_interface import call_gemini_json, call_gemini_text # <--- 2. CHANGE THIS
from prompts import OBJECT_EXTRACTION_PROMPT # We removed summary step
# Import graph reading function
from graph_db import get_graph_nx

# ... (encoding = tiktoken...) ...
# ... (chunk_text function...) ...

# --- Object Extraction (Use Gemini with Rate Limiting) ---
def extract_objects(chunks: List[str]) -> List[Object]:
    """Extracts entities and relationships from text chunks using Gemini."""
    objects = []
    for i, chunk in enumerate(chunks):
        print(f"Extracting objects from chunk {i+1}/{len(chunks)}...")
        prompt = f"{OBJECT_EXTRACTION_PROMPT}\n\nText:\n{chunk}"
        
        response = call_gemini_json(prompt) # <--- 3. This now calls Gemini
        
        if isinstance(response, list):
            valid_objects = [obj for obj in response if isinstance(obj, dict) and "type" in obj and "object" in obj]
            objects.extend(valid_objects)
        elif isinstance(response, dict):
            print("  - Warning: LLM returned a single dict, wrapping in list.")
            if "type" in response and "object" in response:
                objects.append(response)
        else:
            print(f"Warning: Expected a list or dict from object extraction, but got {type(response)}")

        # --- 4. THIS IS THE FIX ---
        # Wait 6.1 seconds to stay under the 10 requests/minute limit
        print("  - Waiting 6.1s to respect free tier rate limit...")
        time.sleep(6.1) 
        # --- END FIX ---
            
    return objects

# ... (rest of your core_logic.py file, NO summarise_objects) ...