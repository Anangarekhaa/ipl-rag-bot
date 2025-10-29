from flask import Flask, request, jsonify
from flask_cors import CORS
import os, re, nltk
from nltk.corpus import stopwords
from spellchecker import SpellChecker
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
import mysql.connector

# Pinecone + LangChain imports
from pinecone import Pinecone as PineconeClient
from langchain_pinecone import PineconeVectorStore
from langchain_cohere import ChatCohere
from langchain_experimental.sql import SQLDatabaseChain
from langchain.chains import ConversationalRetrievalChain, LLMChain
from langchain.memory import ConversationBufferMemory
from langchain_community.utilities import SQLDatabase
from langchain.prompts import PromptTemplate


# Load environment variables

load_dotenv()
app = Flask(__name__)
CORS(app)


# Initialize Pinecone

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
pc = PineconeClient(api_key=PINECONE_API_KEY)
index = pc.Index("news-rag")

# Embedding model
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to Pinecone vectorstore
vectorstore = PineconeVectorStore(index=index, embedding=embed_model.encode, text_key="text")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# Initialize Cohere

COHERE_API_KEY = os.getenv("COHERE_API_KEY")
llm = ChatCohere(api_key=COHERE_API_KEY)


# SQL Database setup

try:
    db = SQLDatabase.from_uri(
        f"mysql+mysqlconnector://{os.getenv('SQL_USER')}:{os.getenv('SQL_PASSWORD')}@{os.getenv('SQL_HOST')}/{os.getenv('SQL_DATABASE')}"
    )
    sql_chain = SQLDatabaseChain.from_llm(llm, db)
    print("✅ Connected to SQL successfully.")
except Exception as e:
    print("❌ SQL connection failed:", e)
    sql_chain = None


# Preprocessing

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
spell = SpellChecker()

def preprocess_input(text):
    text = text.lower()
    words = re.findall(r'\b\w+\b', text)
    words = [spell.correction(word) for word in words if word not in stop_words]
    return " ".join(words)


# Fallback LLM prompt (concise IPL-only answers)

fallback_prompt = PromptTemplate(
    input_variables=["question"],
    template=(
        "You are an IPL statistics assistant. "
        "Answer the question ONLY using IPL data. "
        "If you do not know the answer, reply exactly: 'Data not available.' "
        "Return short, concise answers (bullet points or table if needed).\n\n"
        "Question: {question}\nAnswer:"
    )
)
fallback_chain = LLMChain(llm=llm, prompt=fallback_prompt)


# Conversation memory & RAG

memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

def answer_question(user_input: str):
    processed_input = preprocess_input(user_input)

    # 1️⃣ Try Pinecone retrieval first
    try:
        results = retriever.get_relevant_documents(processed_input)
        if results:
            snippet = results[0].page_content.strip()
            if snippet:
                return snippet
    except Exception as e:
        print("Pinecone retrieval error:", e)

    # 2️⃣ Try SQL chain next
    if sql_chain:
        try:
            sql_result = sql_chain.invoke({"query": processed_input})
            if sql_result and isinstance(sql_result, dict):
                result_text = sql_result.get("result")
                if result_text:
                    return result_text
        except Exception as e:
            print("SQL chain error:", e)

    # 3️⃣ Fallback to Cohere LLM
    try:
        fallback_response = fallback_chain.run(question=user_input)
        return fallback_response
    except Exception as e:
        print("Cohere fallback error:", e)
        return "Data not available."


# API Endpoint

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_input = data.get("message", "")
    answer = answer_question(user_input)
    return jsonify({"response": answer})


# Run Flask app

if __name__ == "__main__":
    app.run(debug=True, port=5000)
