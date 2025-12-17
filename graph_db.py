# graph_db.py
from neo4j import GraphDatabase
import networkx as nx
import os
from dotenv import load_dotenv

load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
USER = os.getenv("NEO4J_USER", "neo4j")
PASSWORD = os.getenv("NEO4J_PASSWORD", "password") # Default if not set

try:
    driver = GraphDatabase.driver(URI, auth=(USER, PASSWORD))
    driver.verify_connectivity()
    print("Successfully connected to Neo4j.")
except Exception as e:
    print(f"Failed to connect to Neo4j: {e}")
    driver = None

def add_objects_to_graph(objects: list):
    """Takes a list of object dicts and writes them to Neo4j."""
    if not driver:
        print("Neo4j driver not initialized. Skipping graph update.")
        return

    # Ensure constraints for faster merging (optional but recommended)
    try:
        with driver.session() as session:
            session.run("CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE")
    except Exception as e:
        print(f"Could not create constraint (may already exist): {e}")


    added_count = 0
    with driver.session() as session:
        for obj in objects:
            if not isinstance(obj, dict): continue

            obj_type = obj.get("type")
            obj_content = obj.get("object", {})

            try:
                if obj_type == "entity" and obj_content.get("name"):
                    session.run(
                        """
                        MERGE (n:Entity {name: $name}) 
                        SET n.type = $type, n.description = $desc
                        """,
                        name=obj_content["name"],
                        type=obj_content.get("type", "Unknown"),
                        desc=obj_content.get("description", "")
                    )
                    added_count += 1
                elif obj_type == "relationship":
                    rel = obj_content
                    from_entity = rel.get("from_entity", {}).get("name")
                    to_entity = rel.get("to_entity", {}).get("name")
                    label = rel.get("label", "RELATED").replace(" ", "_").upper() # Sanitize label

                    if from_entity and to_entity and label:
                        session.run(
                            f"""
                            MERGE (a:Entity {{name: $from_name}})
                            MERGE (b:Entity {{name: $to_name}})
                            MERGE (a)-[r:`{label}` {{strength: $strength}}]->(b)
                            """,
                            from_name=from_entity,
                            to_name=to_entity,
                            strength=rel.get("strength", 0.5)
                        )
                        added_count += 1
            except Exception as e:
                print(f"Error adding object to graph: {obj} -> {e}")
    print(f"Attempted to add/update {added_count} nodes/relationships in Neo4j.")


def get_graph_nx() -> nx.Graph:
    """Reads the full graph from Neo4j and returns it as a NetworkX object."""
    if not driver:
        print("Neo4j driver not initialized. Returning empty graph.")
        return nx.Graph()

    G = nx.Graph()
    try:
        with driver.session() as session:
            # Get nodes
            node_result = session.run("MATCH (n:Entity) RETURN n.name AS name")
            for record in node_result:
                if record["name"]:
                    G.add_node(record["name"])

            # Get relationships (handle different labels dynamically)
            rel_result = session.run("MATCH (a:Entity)-[r]->(b:Entity) RETURN a.name AS from_name, b.name AS to_name, type(r) AS label, r.strength AS strength")
            for record in rel_result:
                if record["from_name"] and record["to_name"]:
                    G.add_edge(
                        record["from_name"],
                        record["to_name"],
                        desc=record["label"],
                        strength=record["strength"]
                    )
        print(f"Read graph from Neo4j: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    except Exception as e:
        print(f"Error reading graph from Neo4j: {e}")
    return G

def close_driver():
    if driver:
        driver.close()
        print("Neo4j driver closed.")