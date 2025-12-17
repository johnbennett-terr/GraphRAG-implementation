# llm_interface.py
import google.generativeai as genai
import os
import time
import json
import re
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --- IMPORTANT ---
# Set this to a model your free tier key has access to
# 'gemini-pro' is the most common one.
GEMINI_MODEL = "gemini-pro" 

def call_gemini_text(prompt: str, model: str = GEMINI_MODEL):
    """Call Gemini and return plain text output."""
    print(f"  - Calling Gemini API ({model})...")
    try:
        model_obj = genai.GenerativeModel(model)
        response = model_obj.generate_content(prompt)
        print("  - Gemini call successful.")
        return response.text.strip()
    except Exception as e:
        print(f"Error calling Gemini: {e}")
        # Return empty on error
        return "" 

def call_gemini_json(prompt: str, model: str = GEMINI_MODEL):
    """Call Gemini, try to extract and parse JSON."""
    json_prompt = f"{prompt}\n\nIMPORTANT: Respond ONLY with a valid JSON list that conforms to the schema. Do not include any explanation or markdown formatting."
    
    text = call_gemini_text(json_prompt, model=model)
    if not text:
        return []

    # Regex to find a JSON code block, allowing for flexible whitespace
    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        # If no ```json``` block, assume the whole response is the JSON
        json_str = text.strip()

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON PARSE FAILED: {e}")
        print(f"--- Failed to parse this string ---\n{json_str}\n---------------------------------")
        return []