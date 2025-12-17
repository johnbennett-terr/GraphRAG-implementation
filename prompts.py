# prompts.py

OBJECT_EXTRACTION_PROMPT = """
You are an expert data extraction system. Extract all entities and relationships from the provided text based on the following schemas.

Your output MUST be ONLY a single, valid JSON list (an array) of objects. Each object in the list MUST conform to ONE of the following two schemas:

1. Entity Schema:
{
  "type": "entity",
  "object": {
    "name": "<Name of the entity>",
    "type": "<Type of the entity (e.g., Person, Organization, Concept, Course)>",
    "description": "<Brief description of the entity based on the text>"
  }
}

2. Relationship Schema:
{
  "type": "relationship",
  "object": {
    "from_entity": {"name": "<Name of the source entity>"},
    "to_entity": {"name": "<Name of the target entity>"},
    "label": "<Label describing the relationship (e.g., WORKS_AT, DESCRIBES, REQUIRES, HAS_OBJECTIVE)>",
    "strength": <A float between 0.0 and 1.0 indicating confidence, e.g., 0.9>
  }
}

RULES:
- Extract ALL relevant entities and relationships. Be comprehensive.
- Use concise and informative names and labels.
- Ensure relationship labels are verb phrases or short prepositions (e.g., PART_OF, HAS_SYMPTOM, STUDIED_BY). Use underscores for spaces in labels.
- Refer to entities exactly by the name you assigned in the entity object.
- Set strength based on how explicit the relationship is (e.g., 0.9 for direct statements, 0.6 for implied).
- If no entities or relationships are found, return an empty list: []
"""

SUMMARY_PROMPT = """
You are an expert data consolidation system. You will receive a JSON list containing potentially duplicate or fragmented entities and relationships extracted from overlapping text chunks.

Your task is to:
1. Analyze the provided list of objects.
2. Merge duplicate or highly similar entities into a single, representative entity (choose the most complete description). Update relationships to point to the merged entity name.
3. Consolidate relationships where appropriate (e.g., if the same relationship is stated multiple times).
4. Return a NEW, CLEANER list of objects in the EXACT JSON format specified below.

The output list MUST be a single, valid JSON list (an array) of objects conforming to ONE of these two schemas:

1. Entity Schema:
{
  "type": "entity",
  "object": { "name": "...", "type": "...", "description": "..." }
}

2. Relationship Schema:
{
  "type": "relationship",
  "object": { "from_entity": {"name": "..."}, "to_entity": {"name": "..."}, "label": "...", "strength": 0.0 }
}

RULES:
- Do NOT output any text, explanation, or markdown before or after the JSON list.
- Your entire response MUST be ONLY the JSON list.
- If the consolidation results in an empty list, return: []
"""