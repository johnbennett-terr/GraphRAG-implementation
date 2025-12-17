import os
import json
import re
from typing import List
from dotenv import load_dotenv
import networkx as nx
from networkx import Graph
from cdlib import algorithms
import google.generativeai as genai
import tiktoken
from pypdf import PdfReader
import time
import pyvis

# Assuming these files exist as per your project structure
from data_types import Object
from prompts import OBJECT_EXTRACTION_PROMPT, SUMMARY_PROMPT


# -------------------------------
# Setup Gemini
# -------------------------------
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
GEMINI_MODEL = "models/gemini-flash-latest" # Using a capable and recent model

# Use tiktoken for consistent token counting
encoding = tiktoken.get_encoding("cl100k_base")


# -------------------------------
# Gemini helper functions
# -------------------------------
def call_gemini_text(prompt: str, model: str = GEMINI_MODEL):
    """Call Gemini and return plain text output, handling rate limits."""
    
    # This loop will keep trying until the API call is successful
    while True:
        try:
            print("  - Sending API request to Gemini...")
            model_obj = genai.GenerativeModel(model)
            response = model_obj.generate_content(prompt)
            
            # --- THIS IS THE FIX ---
            # Wait for 6.1 seconds AFTER a successful call
            # to stay under the 10-requests-per-minute limit.
            print("  - Request successful. Waiting 6.1s for rate limit...")
            time.sleep(6.1) 
            # ---------------------
            
            return response.text.strip()
            
        except Exception as e:
            # Check if this is a rate limit error (429)
            if "429" in str(e):
                print("  - Hit rate limit. Waiting 60 seconds to retry...")
                time.sleep(60) # Wait for the quota to reset
            else:
                # It's a different error
                print(f"Error calling Gemini: {e}")
                # Wait 6.1s anyway to be safe before next loop iteration
                time.sleep(6.1)
                return "" # Return empty string on other errors


def call_gemini_json(prompt: str, model: str = GEMINI_MODEL):
    """Call Gemini, find a JSON object in the response, and parse it."""
    text = call_gemini_text(prompt, model=model)
    
    if not text: # Handle empty string from a failed call
        return []

    json_match = re.search(r'```json\s*([\s\S]*?)\s*```', text)
    if json_match:
        json_str = json_match.group(1)
    else:
        json_str = text

    try:
        return json.loads(json_str)
    except json.JSONDecodeError as e:
        print(f"JSON PARSE FAILED: {e}")
        print(f"--- Failed to parse this string ---\n{json_str}\n---------------------------------")
        return []


# -------------------------------
# Chunking
# -------------------------------
def chunk_text(texts: List[str], size: int = 800, overlap: int = 100) -> List[str]:
    """Chunks a list of texts into smaller segments based on token count."""
    chunks = []
    for text in texts:
        if not text:
            continue
        tokens = encoding.encode(text)
        for i in range(0, len(tokens), size - overlap):
            chunk_tokens = tokens[i : i + size]
            chunk_text = encoding.decode(chunk_tokens)
            chunks.append(chunk_text)
    return chunks


# -------------------------------
# Object Extraction
# -------------------------------
def extract_objects(chunks: List[str]) -> List[Object]:
    """Extracts entities and relationships from text chunks."""
    objects = []
    for i, chunk in enumerate(chunks):
        print(f"Extracting objects from chunk {i+1}/{len(chunks)}...")
        prompt = f"{OBJECT_EXTRACTION_PROMPT}\n\nText:\n{chunk}"
        response = call_gemini_json(prompt)
        if isinstance(response, list):
            objects.extend(response)
    return objects


# -------------------------------
# Object Summarization (Consolidation)
# -------------------------------
def summarise_objects(objects: List[Object], batch_size: int = 100) -> List[Object]:
    """Consolidates and de-duplicates objects using an LLM."""
    summarised_objects = []
    for i in range(0, len(objects), batch_size):
        batch = objects[i : i + batch_size]
        
        # Convert the batch of dicts into a JSON string for the prompt
        batch_json_str = json.dumps(batch, indent=2)

        prompt = f"{SUMMARY_PROMPT}\n\n{batch_json_str}"
        response = call_gemini_json(prompt)
        
        # The prompt asks for a list, so we expect a list back
        if isinstance(response, list):
            summarised_objects.extend(response)
            
    return summarised_objects


# -------------------------------
# Build Graph
# -------------------------------
def build_graph(summaries: list) -> Graph:
    """Builds a NetworkX graph from a list of summarized objects."""
    G = nx.Graph()
    for obj in summaries:
        if not isinstance(obj, dict):
            continue
        obj_type = obj.get("type")
        obj_content = obj.get("object", {})

        if obj_type == "entity" and obj_content.get("name"):
            G.add_node(obj_content["name"])
        elif obj_type == "relationship":
            rel = obj_content
            from_entity = rel.get("from_entity", {}).get("name")
            to_entity = rel.get("to_entity", {}).get("name")
            if from_entity and to_entity:
                G.add_edge(
                    from_entity,
                    to_entity,
                    desc=rel.get("label", ""),
                    strength=rel.get("strength", 0.5),
                )
    return G


# -------------------------------
# Community Detection
# -------------------------------
def get_communities_from_graph(graph: Graph) -> List[list]:
    """Finds communities in the graph using the Leiden algorithm."""
    all_communities = []
    # Process each connected component of the graph separately
    for component_nodes in nx.connected_components(graph):
        subgraph = graph.subgraph(component_nodes)
        if len(subgraph.nodes) > 1:
            try:
                # Use cdlib for community detection
                leiden_communities = algorithms.leiden(subgraph)
                for community in leiden_communities.communities:
                    all_communities.append(community)
            except Exception as e:
                print(f"Could not run community detection on a subgraph: {e}")
                # As a fallback, treat the whole component as one community
                all_communities.append(list(subgraph.nodes))
        elif len(subgraph.nodes) == 1:
            # Handle single-node components
            all_communities.append(list(subgraph.nodes))
    return all_communities


# -------------------------------
# Summarize Communities
# -------------------------------
def summarise_communities(communities: List[list], graph: Graph) -> List[str]:
    """Generates a natural language summary for each community."""
    summaries = []
    for i, community in enumerate(communities):
        print(f"Summarizing community {i+1}/{len(communities)}...")
        subgraph = graph.subgraph(community)
        nodes = list(subgraph.nodes())
        edges = list(subgraph.edges(data=True))

        community_desc = f"This community has {len(nodes)} members: {', '.join(nodes)}.\nRelationships:\n"
        for source, target, data in edges:
            desc = data.get("desc", "is connected to")
            strength = data.get("strength", "N/A")
            community_desc += f"- {source} {desc} {target} (strength: {strength})\n"

        prompt = (
            "You are a data analyst. Summarize the following community of entities and relationships "
            "into a single, coherent paragraph. What is the main theme or topic of this cluster?\n\n"
            + community_desc
        )
        summary = call_gemini_text(prompt)
        summaries.append(summary)
    return summaries


# -------------------------------
# Query Answering
# -------------------------------
def answer_user_query(community_summaries: List[str], query: str) -> str:
    """Answers a user query by synthesizing answers from community summaries."""
    if not community_summaries:
        return "I couldn't find any relevant communities in the documents to answer your query."

    community_answers = []
    print("Generating answers from each community...")
    for summary in community_summaries:
        prompt = (
            "Use the following summary to answer the user's query. "
            "If the summary is not relevant to the query, say 'This community is not relevant.'\n\n"
            f"Summary:\n{summary}\n\nQuery: {query}"
        )
        response = call_gemini_text(prompt)
        community_answers.append(response)

    print("Combining answers into a final response...")
    combine_prompt = (
        "You are a helpful assistant. Combine the following answers into a single, concise response to the user's original query. "
        "Filter out any answers that stated they were not relevant.\n\n"
        f"User Query: {query}\n\n"
        "Community-level Answers:\n"
        + "\n---\n".join(community_answers)
    )
    final_answer = call_gemini_text(combine_prompt)
    return final_answer


# -------------------------------
# Main
# -------------------------------
def main():
    """Main function to run the complete GraphRAG pipeline."""
    input_dir = "input"
    os.makedirs(input_dir, exist_ok=True)

    texts = []
    print("--- 1. Reading and Parsing Documents ---")
    for file in os.listdir(input_dir):
        file_path = os.path.join(input_dir, file)
        
        if file.endswith(".txt"):
            print(f"Reading text file: {file}")
            with open(file_path, "r", encoding="utf-8") as f:
                texts.append(f.read())
        
        elif file.endswith(".pdf"):
            print(f"Reading PDF file: {file}")
            try:
                reader = PdfReader(file_path)
                pdf_text = "".join(page.extract_text() for page in reader.pages if page.extract_text())
                texts.append(pdf_text)
            except Exception as e:
                print(f"  -> Error reading PDF {file}: {e}")

    if not texts:
        print("No text or PDF files found in 'input' directory. Exiting.")
        return

    print("\n--- 2. Chunking Texts ---")
    chunks = chunk_text(texts)
    print(f"Texts divided into {len(chunks)} chunks.")
    if not chunks:
        print("No text could be chunked. Exiting.")
        return

    print("\n--- 3. Extracting Objects (Entities & Relationships) ---")
    objects = extract_objects(chunks)
    print(f"{len(objects)} objects extracted.")
    if not objects:
        print("No objects were extracted. Check your prompts and API key. Exiting.")
        return

    print("\n--- 4. Consolidating Objects ---")
    summaries = summarise_objects(objects)
    print(f"{len(summaries)} consolidated objects.")
    print("  -> Saving consolidated objects to file...")
    with open("consolidated_objects.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=4)
    if not summaries:
        print("Object consolidation failed. Exiting.")
        return

    print("\n--- 5. Building Knowledge Graph ---")
    g = build_graph(summaries)
    print(f"Graph built with {g.number_of_nodes()} nodes and {g.number_of_edges()} edges.")
    if g.number_of_nodes() > 0:
        print("  -> Generating interactive graph visualization...")
        
        # 1. Import the library
        from pyvis.network import Network
        
        # 2. Create a Pyvis network object
        net = Network(height="800px", width="100%", notebook=True, heading="My GraphRAG")
        
        # 3. Load your networkx graph into it
        net.from_nx(g)
        
        # 4. Add physics controls and save the file
        net.show_buttons(filter_=['physics'])
        net.save_graph("graph_visualization.html")
        print("  -> Interactive graph saved to 'graph_visualization.html'")

    print("\n--- 6. Finding Communities ---")
    communities = get_communities_from_graph(g)
    print(f"{len(communities)} communities found.")

    print("\n--- 7. Summarizing Communities ---")
    community_summaries = summarise_communities(communities, g)
    print(f"{len(community_summaries)} community summaries generated.")

    print("\n--- 8. Answering Query ---")
    query = "What are the main themes and key relationships in these documents?"
    answer = answer_user_query(community_summaries, query)
    
    print("\n--- FINAL ANSWER ---")
    print(answer)


if __name__ == "__main__":
    main()