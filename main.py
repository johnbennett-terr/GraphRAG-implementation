# main.py (No ChromaDB version)
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Dict, Any
import os
from pypdf import PdfReader
import json
import uvicorn
from io import BytesIO
from dotenv import load_dotenv
from fastapi import BackgroundTasks
from pypdf import PdfReader
from io import BytesIO
import pytesseract
from pdf2image import convert_from_bytes

# Load environment variables first
load_dotenv()

# Import core logic functions and DB interactions
try:
    from core_logic import (
        chunk_text,
        extract_objects,
        # get_communities_from_graph, # Not used by this query endpoint
        # summarise_communities,    # Not used by this query endpoint
    )
    # Import graph_db functions for direct interaction
    from graph_db import (
        add_objects_to_graph,
        close_driver,
        get_graph_nx,
        driver as neo4j_driver, # Import driver for direct queries
    )
    from llm_interface import (
        call_ollama_text,
        call_ollama_json, # Import JSON variant too
    )
except ImportError as e:
    print(f"Error importing modules: {e}")
    print(
        "Please ensure graph_db.py, llm_interface.py, and core_logic.py exist and are correct."
    )


# --- FastAPI App Setup ---
app = FastAPI(title="GraphRAG Chatbot API (Neo4j Direct)")

# --- REMOVED ChromaDB Setup ---


# --- API Models ---
class Query(BaseModel):
    question: str
    retrieval_strategy: str = "neighbors"  # Example: 'neighbors', 'vector', 'cypher'
    neighbor_hops: int = 1  # For neighbor strategy


class IngestResponse(BaseModel):
    message: str
    filename: str
    objects_extracted: int
    


# REMOVED CommunityRefreshResponse


class QueryResponse(BaseModel):
    answer: str
    retrieved_contexts: List[
        Dict[str, Any]
    ]  # Context will be structured graph data


def process_uploaded_file(contents: bytes, filename: str) -> str:
    """Extracts text content from uploaded .txt or .pdf files (handles OCR)."""
    text = ""
    lower_filename = filename.lower()
    print(f"Processing {filename}...")

    if lower_filename.endswith(".txt"):
        try:
            text = contents.decode("utf-8")
        except UnicodeDecodeError:
            text = contents.decode("latin-1", errors='ignore')
        
    elif lower_filename.endswith(".pdf"):
        # --- FIRST, TRY FAST DIGITAL EXTRACTION ---
        try:
            print(f"  - Attempting digital text extraction (pypdf)...")
            reader = PdfReader(BytesIO(contents))
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            print(f"  - pypdf failed: {e}")
            text = "" # Ensure text is empty if pypdf fails

        # --- IF NO TEXT, FALL BACK TO OCR ---
        if not text or len(text.strip()) < 20: # If pypdf found no/little text
            print(f"  - No digital text found. Falling back to OCR (pytesseract)...")
            try:
                # 1. Convert PDF pages to images
                # You might need to specify the poppler path if it's not in your system PATH
                # poppler_path=r"C:\poppler\poppler-24.02.0\bin"
                images = convert_from_bytes(contents, poppler_path=None) 
                
                # 2. Run OCR on each image
                ocr_text = ""
                for i, img in enumerate(images):
                    print(f"    - Running OCR on page {i+1}...")
                    ocr_text += pytesseract.image_to_string(img) + "\n"
                
                text = ocr_text
                print(f"  - OCR extraction complete.")

            except Exception as ocr_error:
                print(f"  - OCR processing also failed: {ocr_error}")
                raise HTTPException(status_code=500, detail=f"Failed to parse PDF with pypdf and OCR: {ocr_error}")
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {filename}.")

    if not text:
        print(f"Warning: No text extracted from {filename} after all attempts.")
    return text
# --- Helper function for the background task ---
def run_ingestion_task(contents: bytes, filename: str):
    """The actual processing logic that will run in the background."""
    print(f"Background task started: Ingesting {filename}...")
    try:
        text = process_uploaded_file(contents, filename)
        if not text:
            print(f"Background task: No text extracted from {filename}. Aborting.")
            return

        print(f"Background task: Chunking {filename}...")
        chunks = chunk_text([text])
        if not chunks:
            print(f"Background task: No chunks generated from {filename}.")
            return

        print(f"Background task: Extracting objects from {len(chunks)} chunks...")
        extracted_objects = extract_objects(chunks)
        if not extracted_objects:
            print(f"Background task: No objects extracted from {filename}.")
            return

       # ... (inside run_ingestion_task)
        # --- CONSOLIDATION STEP REMOVED ---
        # The 'extracted_objects' list will be used directly.
        # Neo4j's MERGE command will handle de-duplication.

        print(f"Background task: Adding {len(extracted_objects)} extracted objects to Neo4j...")
        add_objects_to_graph(extracted_objects) # Pass the raw extracted objects

        print(f"--- Background task FINISHED: Successfully ingested {filename} ---")

    except Exception as e:
        print(f"--- Background task ERROR: {e} ---")
        # Log the full traceback if possible
        import traceback
        traceback.print_exc()


# --- MODIFIED API Endpoint ---
@app.post("/ingest/", response_model=IngestResponse)
async def ingest_document(
    file: UploadFile = File(...), background_tasks: BackgroundTasks = BackgroundTasks()
):
    """
    Receives a document, saves it temporarily, and schedules a background
    task for extraction, consolidation, and graph insertion.
    Returns an immediate response.
    """
    print(f"--- Received file for ingestion: {file.filename} ---")
    contents = await file.read()

    # Add the heavy work to the background
    background_tasks.add_task(run_ingestion_task, contents, file.filename)

    # Return an immediate response to the user
    print(f"File {file.filename} queued for background ingestion.")
    return IngestResponse(
        message=f"File {file.filename} received and queued for ingestion in the background.",
        filename=file.filename,
        objects_extracted=-1  # Use -1 to indicate "processing"
)
# --- REMOVED /refresh_communities/ Endpoint ---


# --- NEW /query/ Endpoint Logic ---
@app.post("/query/", response_model=QueryResponse)
async def answer_query(query: Query):
    """
    Answers a user's question using RAG by querying Neo4j directly.
    """
    print(f"--- Received Query: {query.question} ---")
    if not neo4j_driver:
        raise HTTPException(
            status_code=500, detail="Neo4j connection not available."
        )

    retrieved_contexts_structured = []
    context_str_for_llm = (
        "No specific context found in the graph."  # Default
    )

    # --- Implement Neo4j Retrieval Logic Here ---
    try:
        if query.retrieval_strategy == "neighbors":
            print(f"Using 'neighbors' strategy (hops={query.neighbor_hops})...")
            # 1. Identify key entities in the question (using LLM)
            entity_prompt = f"Extract the key entity names (people, places, organizations, concepts) mentioned in this question: \"{query.question}\". Respond ONLY with a Python-compatible list of strings, e.g., [\"Entity One\", \"Entity Two\"]."
            entity_names_str = call_ollama_text(entity_prompt)
            
            try:
                # Basic parsing, might need refinement
                entity_names = eval(entity_names_str)
                if not isinstance(entity_names, list):
                    entity_names = []
            except Exception as e:
                print(f"Could not parse entities from LLM response: {entity_names_str}. Error: {e}")
                entity_names = []  # Fallback if parsing fails

            print(f"Identified entities: {entity_names}")

            if not entity_names:
                print("No entities identified in query for neighbor search.")
            else:
                # 2. Query Neo4j for neighbors of these entities
                hops = max(1, min(int(query.neighbor_hops), 3)) # Ensure hops are 1-3
                cypher_query = f"""
                 MATCH (e:Entity) WHERE e.name IN $entity_names
                 CALL {{
                     WITH e
                     MATCH path = (e)-[*1..{hops}]-(neighbor:Entity)
                     UNWIND relationships(path) AS r
                     RETURN e AS entity, r, neighbor
                 }}
                 RETURN DISTINCT e.name AS entityName, 
                                 type(r) as relType, 
                                 startNode(r).name AS startNodeName,
                                 endNode(r).name AS endNodeName
                 LIMIT 50 // Limit results to avoid overwhelming context
                 """
                
                with neo4j_driver.session() as session:
                    results = session.run(cypher_query, entity_names=entity_names)
                    context_lines = []
                    for record in results:
                        line = f"- {record['startNodeName']} --[{record['relType']}]--> {record['endNodeName']}"
                        retrieved_contexts_structured.append(record.data())
                        context_lines.append(line)
                    
                    if context_lines:
                        # Remove duplicates
                        context_lines = sorted(list(set(context_lines)))
                        context_str_for_llm = "Found the following relationships in the knowledge graph:\n" + "\n".join(context_lines)
                        print(f"Retrieved {len(context_lines)} relationships from Neo4j.")
                    else:
                        print("Found entities but no relevant neighbors in Neo4j within specified hops.")

        elif query.retrieval_strategy == "vector":
            print("Neo4j vector search strategy not fully implemented yet.")
            # This would require you to:
            # 1. Embed nodes/rels during ingestion.
            # 2. Create a vector index in Neo4j.
            # 3. Embed the query.question.
            # 4. Run a vector similarity search Cypher query.
            pass

        elif query.retrieval_strategy == "cypher":
            print("Text-to-Cypher strategy not fully implemented yet.")
            # This would require you to:
            # 1. Get graph schema from Neo4j.
            # 2. Prompt Ollama to generate a Cypher query.
            # 3. Execute the generated Cypher.
            pass
        else:
            print(f"Unknown retrieval strategy: {query.retrieval_strategy}")

    except Exception as e:
        print(f"Error during Neo4j retrieval: {e}")
        context_str_for_llm = "An error occurred while querying the knowledge graph."

    # --- Context is now in context_str_for_llm ---

    # 2. AUGMENT prompt
    prompt = f"""
    You are an assistant answering questions based ONLY on the provided context from a knowledge graph.
    If the context is relevant, use it to answer.
    If the context says 'No specific context found' or an error occurred, or if the context seems irrelevant to the question, answer based on general knowledge but clearly state that the specific information was not found in the graph.
    Be concise.

    CONTEXT:
    {context_str_for_llm}

    QUESTION:
    {query.question}

    ANSWER:
    """

    # 3. GENERATE answer using Ollama
    print("Generating final answer using Ollama...")
    final_answer = call_ollama_text(prompt)

    print("--- Query finished ---")
    return QueryResponse(
        answer=final_answer, retrieved_contexts=retrieved_contexts_structured
    )


# --- Graceful Shutdown Event ---
@app.on_event("shutdown")
def shutdown_event():
    """Closes the Neo4j driver connection when the FastAPI app shuts down."""
    print("FastAPI server shutting down. Closing Neo4j connection...")
    close_driver()  # close_driver from graph_db
    print("Neo4j connection closed.")


# --- Run with Uvicorn ---
if __name__ == "__main__":
    print("Starting FastAPI server directly using Uvicorn...")
    # Use reload=True for development to automatically restart on code changes
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)