# app.py
import streamlit as st
import requests
import os

# --- Configuration ---
FASTAPI_URL = "http://127.0.0.1:8000" # Your FastAPI backend URL

# --- Streamlit Page Setup ---
st.set_page_config(page_title="GraphRAG Chatbot", layout="wide")
st.title("📄 GraphRAG Chatbot")
st.markdown("Upload documents and ask questions about their content.")
st.divider()

# --- Sidebar for Uploading and Refreshing ---
with st.sidebar:
    st.header("Upload Document")
    uploaded_file = st.file_uploader("Choose a .txt or .pdf file", type=["txt", "pdf"])

    if uploaded_file is not None:
                if st.button("Ingest Document"):
                    with st.spinner(f"Sending {uploaded_file.name} to backend..."):
                        files = {'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                        try:
                            # Set a SHORT timeout, as the response should be immediate
                            response = requests.post(f"{FASTAPI_URL}/ingest/", files=files, timeout=30) 
                            response.raise_for_status() # Raise an exception for bad status codes

                            # Handle the new "queued" message
                            st.success(f"File {uploaded_file.name} queued for ingestion! Check backend logs for progress.")
                        
                        except requests.exceptions.Timeout:
                            st.error("Error: The server took too long to respond (timeout).")
                        except requests.exceptions.RequestException as e:
                            st.error(f"Error during ingestion: {e}")
                        except Exception as e:
                            st.error(f"An unexpected error occurred: {e}")
                            st.error(f"Response content: {response.content if 'response' in locals() else 'No response'}")
                        else:
                            if response.status_code == 200:
                                # Handle the new background task response
                                st.success(f"File {uploaded_file.name} queued for ingestion! Check backend logs for progress.")
                            else:
                                st.error(f"Ingestion failed with status {response.status_code}: {response.text}")


   

# --- Main Chat Interface ---
st.header("Ask Questions")

# Initialize chat history in session state if it doesn't exist
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display past chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Optionally display retrieved contexts
        if "contexts" in message and message["contexts"]:
            with st.expander("Retrieved Contexts"):
                for i, context in enumerate(message["contexts"]):
                     st.text_area(f"Context {i+1}", context, height=100, key=f"context_{message['id']}_{i}")


# Get user input
if prompt := st.chat_input("What is your question?"):
    # Add user message to chat history
    user_message = {"role": "user", "content": prompt, "id": len(st.session_state.messages)}
    st.session_state.messages.append(user_message)

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Call FastAPI backend to get the answer
    with st.spinner("Thinking..."):
        try:
            response = requests.post(
                f"{FASTAPI_URL}/query/",
                json={"question": prompt, "top_k": 3}, # Request top 3 contexts
                timeout=120 # Timeout for query
            )
            response.raise_for_status()
            result = response.json()
            answer = result.get("answer", "Sorry, I couldn't get an answer.")
            retrieved_contexts = result.get("retrieved_contexts", [])

            # Add assistant message to chat history
            assistant_message = {
                "role": "assistant", 
                "content": answer, 
                "contexts": retrieved_contexts,
                "id": len(st.session_state.messages)
                }
            st.session_state.messages.append(assistant_message)

            # Display assistant message
            with st.chat_message("assistant"):
                st.markdown(answer)
                if retrieved_contexts:
                    with st.expander("Retrieved Contexts"):
                         for i, context in enumerate(retrieved_contexts):
                             st.text_area(f"Context {i+1}", context, height=100, key=f"context_{assistant_message['id']}_{i}")


        except requests.exceptions.RequestException as e:
            st.error(f"Error querying backend: {e}")
            assistant_message = {"role": "assistant", "content": f"Error: {e}", "id": len(st.session_state.messages)}
            st.session_state.messages.append(assistant_message)
            with st.chat_message("assistant"):
                st.error(f"Error querying backend: {e}")
        except Exception as e:
             st.error(f"An unexpected error occurred: {e}")
             assistant_message = {"role": "assistant", "content": f"Unexpected Error: {e}", "id": len(st.session_state.messages)}
             st.session_state.messages.append(assistant_message)
             with st.chat_message("assistant"):
                st.error(f"An unexpected error occurred: {e}")