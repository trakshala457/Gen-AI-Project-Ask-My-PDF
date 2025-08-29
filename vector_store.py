# Goal:
# 🔹 Convert the text chunks into embeddings (numerical vectors)
# 🔹 Store those embeddings in a FAISS index for fast retrieval later
# We’ll use:
# sentence-transformers to embed the chunks
# faiss to store and search them efficiently

from sentence_transformers import SentenceTransformer   #loads a pre-trained embedding model
import faiss    #Facebook AI Similarity Search — fast vector indexing
import numpy as np  #for working with vectors as arrays (required by FAISS)

embed_model = SentenceTransformer('all-MiniLM-L6-v2')  # Load the pre-trained model

def create_faiss_index(chunks):     # Function to create a FAISS index from text chunks
    embeddings = embed_model.encode(chunks) # Create embeddings for the chunks     # Convert text chunks to vectors
    dim = embeddings[0].shape[0]  # Get the dimension of the embeddings
    index = faiss.IndexFlatL2(dim)  # Create a FAISS index for L2 distance
    index.add(np.array(embeddings))  # Add the embeddings to the index
    return index, embeddings

def store_embeddings(chunks):
    index, embeddings = create_faiss_index(chunks)  # Create the FAISS index
    return index, embeddings  # Return the index and embeddings for further use

