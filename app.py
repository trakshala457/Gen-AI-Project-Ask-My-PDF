# We’ll now:
# Accept a user query.
# Embed the query using the same model.
# Use FAISS to find similar chunks.
# Pass those chunks + question to Gemini (Google Generative AI) for an answer.

import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from pdf_loader import load_and_chunk_pdf
from vector_store import store_embeddings

# Load environment variables
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
model = genai.GenerativeModel("gemini-2.5-flash")

# Streamlit App UI
st.set_page_config(page_title="Ask My PDF", layout="centered")
st.title("📘 Ask Your PDF – Powered by Gemini")

# File uploader
uploaded_file = st.file_uploader("📤 Upload a PDF", type="pdf")
if uploaded_file is not None:
    text = extract_text_from_pdf(uploaded_file)
    st.session_state["pdf_txt"] = text
if uploaded_file:
    with open(uploaded_file.name, "wb") as f:
        f.write(uploaded_file.read())
    st.success("PDF uploaded successfully!")

    chunks = load_and_chunk_pdf(uploaded_file.name)
    index, embeddings = store_embeddings(chunks)

    # Question input
    question = st.text_input("💬 Ask a question about your PDF")

    if question:
        with st.spinner("🔍 Retrieving relevant content and generating answer..."):

            # Embed the query
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            query_embedding = embedder.encode([question])

            # Search FAISS index
            _, indices = index.search(np.array(query_embedding), k=3)
            similar_chunks = [chunks[i] for i in indices[0]]

            # Create prompt and generate answer
            context = "\n".join(similar_chunks)
            prompt = f"""You are a helpful AI assistant. Based on the following document content, answer the question.

Context:
{context}

Question: {question}
Answer:"""

            response = model.generate_content(prompt)
            answer = response.text.strip()

        # Show result
        st.markdown("### 🧠 Answer:")
        st.write(answer)

        # Show optional context
        with st.expander("📑 Show Context Chunks Used"):
            for i, chunk in enumerate(similar_chunks, 1):
                st.markdown(f"**Chunk {i}:** {chunk}")


# import google.generativeai as genai  # Google Generative AI library
# import os  # for environment variables
# from dotenv import load_dotenv  # to load environment variables from a .env file
# from sentence_transformers import SentenceTransformer  # to embed the query
# import faiss  # for fast vector indexing
# import numpy as np

# from pdf_loader import load_and_chunk_pdf  # Import the function to load and chunk PDF
# from vector_store import store_embeddings

# #load API key
# load_dotenv()
# genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))  # Configure the API key

# # load model
# model = genai.GenerativeModel("gemini-1.0-pro")  # Load the Gemini model

# pdf_path = input("Enter the path to your PDF file: ")  # Accept PDF file path
# chunks = load_and_chunk_pdf(pdf_path)  # Load and chunk the PDF
# index, embeddings = store_embeddings(chunks)  # Store the embeddings in a FAISS index
# query = input("Enter your question: ")  # Accept user query

# def retrieve_similar_chunks(query, index, chunks, top_k=3):
#     embedder = SentenceTransformer('all-MiniLM-L6-v2')  # Load the embedding model
#     query_embedding = embedder.encode([query])  # Embed the query
#     _, indicies = index.search(np.array(query_embedding), top_k)  # Search the index for similar chunks
#     return [chunks[i] for i in indicies[0]]  # Return the top K similar chunks

# similar_chunks = retrieve_similar_chunks(query, index, chunks)  # Retrieve similar chunks

# def answer_query(query, similar_chunks):
#     context = '\n'.join(similar_chunks)  # Join the similar chunks into a context string\
#     prompt = f"""You are a helpful AI assistant. Based on the following document content, answer the question.

# Context:
# {context}

# Qusetion: {query}
# Answer: """
#     response = model.generate_content(prompt)  # Generate the answer using the model
#     return response.text.strip()  # Return the generated answer

# # Add User Input and Run the Flow
# answer = answer_query(query, similar_chunks)  # Get the answer from the model
# print("Answer:", answer)  # Print the answer to the user


#{ 
# to check pdf_loader.py functionality
# This code snippet is used to load a PDF, extract its text, and chunk it into
# from pdf_loader import load_and_chunk_pdf

# # Use the full path with raw string
# chunks = load_and_chunk_pdf(
#     r"C:\Users\hp\Downloads\Introduction to Predicate Logic.pdf"
# )

# print("Number of chunks:", len(chunks))
# print("Sample chunk:\n", chunks[0])
# }


# {
# to check vector_store.py functionality
# This code snippet is used to store embeddings from the text chunks into a vector store.
# from pdf_loader import load_and_chunk_pdf
# from vector_store import store_embeddings

# chunks = load_and_chunk_pdf(r"C:\Users\hp\Downloads\Introduction to Predicate Logic.pdf")

# index, embeddings = store_embeddings(chunks)

# print("Index created with", len(embeddings), "embeddings.")
# }
