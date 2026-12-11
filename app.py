
import streamlit as st
import pandas as pd
import numpy as np
import faiss
import json
import os

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

# Page configuration
st.set_page_config(
    page_title="College FAQ AI Chatbot",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 College FAQ AI Chatbot")
st.write("Ask questions based on our college dataset.")

# Load API key
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

# Load chatbot resources
@st.cache_resource
def load_resources():
    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    index = faiss.read_index("college_faq.index")

    with open("documents.json", "r") as f:
        documents = json.load(f)

    return model, index, documents

try:
    model, index, documents = load_resources()
    client = Groq(api_key=api_key)
except Exception as e:
    st.error(f"Could not load chatbot resources: {e}")
    st.stop()

st.success("AI Chatbot is ready!")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message.get("source"):
            st.caption("Source: " + message["source"])

# User question
question = st.chat_input("Ask your college question...")

if question:
    st.session_state.messages.append(
        {"role": "user", "content": question}
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching dataset..."):

            # Create question embedding
            query_vector = model.encode(
                [question],
                convert_to_numpy=True
            )

            query_vector = np.asarray(
                query_vector,
                dtype="float32"
            )

            faiss.normalize_L2(query_vector)

            # Search FAISS database
            scores, indices = index.search(query_vector, 3)

            best_score = float(scores[0][0])

            if best_score < 0.30:
                answer = (
                    "I could not find this information "
                    "in the provided dataset."
                )
                source = None

            else:
                retrieved_docs = []

                for score, idx in zip(scores[0], indices[0]):
                    if idx >= 0 and score >= 0.30:
                        retrieved_docs.append(
                            documents[int(idx)]
                        )

                context = "\n".join(retrieved_docs)

                # Ask Groq using only retrieved context
                try:
                    response = client.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=[
                            {
                                "role": "system",
                                "content": """
You are a college FAQ assistant.

Answer the user's question using ONLY the
information in the provided context.

Do not use outside knowledge.
Do not invent information.
If the answer is not available in the context,
reply exactly:
I could not find this information in the provided dataset.
"""
                            },
                            {
                                "role": "user",
                                "content": f"""
Context:
{context}

Question:
{question}

Answer using only the context.
"""
                            }
                        ],
                        temperature=0.1,
                        max_completion_tokens=300
                    )

                    answer = response.choices[0].message.content

                    source = ", ".join(
                        str(documents[int(i)])
                        for i in indices[0]
                        if i >= 0 and scores[0][list(indices[0]).index(i)] >= 0.30
                    )

                except Exception as e:
                    answer = f"Groq API error: {e}"
                    source = None

            st.markdown(answer)

            if source:
                with st.expander("View retrieved sources"):
                    st.write(source)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "source": source
        }
    )

st.divider()
st.caption("Powered by Python, FAISS, Sentence Transformers and Groq.")

