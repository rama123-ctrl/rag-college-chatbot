
import pandas as pd
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# Load dataset
df = pd.read_csv("data/college_faq.csv")
df = df.dropna().drop_duplicates()

# Convert records into text
documents = []

for _, row in df.iterrows():
    text = (
        "Question: " + str(row["question"]) +
        " Answer: " + str(row["answer"]) +
        " Category: " + str(row["category"])
    )
    documents.append(text)

print("Loading embedding model...")

# Load sentence transformer
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Generate embeddings
embeddings = model.encode(
    documents,
    convert_to_numpy=True
)

embeddings = np.asarray(embeddings, dtype="float32")

# Normalize vectors
faiss.normalize_L2(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)
index.add(embeddings)

# Save FAISS index
faiss.write_index(index, "college_faq.index")

# Save documents
import json

with open("documents.json", "w") as f:
    json.dump(documents, f, indent=4)

print("Embeddings created successfully!")
print("FAISS index created successfully!")
print("Total documents:", index.ntotal)

