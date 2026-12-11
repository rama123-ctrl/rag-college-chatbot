# RAG-Based College FAQ Chatbot

## Project Description
This project is a Retrieval-Augmented Generation (RAG) chatbot.
It answers college-related questions using a provided FAQ dataset.

If the answer is not available in the dataset, it responds:
"I could not find this information in the provided dataset."

## Technologies Used
- Python
- Pandas
- Sentence Transformers
- FAISS
- Groq API
- Streamlit

## Features
- Loads and cleans the college FAQ dataset.
- Creates embeddings using Sentence Transformers.
- Uses FAISS for similarity search.
- Retrieves relevant information.
- Generates answers using Groq.
- Displays retrieved sources.
- Maintains chat history.
- Avoids answering unsupported questions.

## Installation

1. Clone the repository.
2. Create a virtual environment.
3. Install dependencies:

pip install -r requirements.txt

4. Create a .env file and add your Groq API key:

GROQ_API_KEY=your_api_key

5. Run the application:

streamlit run app.py

## Dataset
The project uses data/college_faq.csv.

## Author
rama123-ctrl
