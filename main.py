from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from huggingface_hub import InferenceClient
import os

# === Setup ===
app = Flask(__name__)
CORS(app)
# Load agenda
agenda_data = [
    "I am actively job hunting.",
    "If a lead is interested in a technical interview, share this booking link: https://cal.com/example-tech",
    "If I pass the technical round and get a final/HR interview, I am excited and will share this link: https://cal.com/example-final-round",
    "If someone asks for my portfolio, I will send them this link: https://portfolio.example.com"
]

# Setup embeddings + FAISS
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
agenda_vectors = embedding_model.encode(agenda_data)
vector_dimension = agenda_vectors.shape[1]
index = faiss.IndexFlatL2(vector_dimension)
index.add(agenda_vectors)

# Setup Hugging Face Inference Client
HF_TOKEN = os.getenv("HF_TOKEN")  # set this as an environment variable
client = InferenceClient(model="meta-llama/Meta-Llama-3-70B-Instruct", token=HF_TOKEN)

# === Core Function ===
def suggest_reply(incoming_email):
    email_vector = embedding_model.encode([incoming_email])
    D, I = index.search(email_vector, k=1)
    retrieved_context = agenda_data[I[0][0]]

    system_prompt = (
        "You are a helpful assistant helping a job applicant draft a polite, professional email. "
        "Use the INSTRUCTION to draft a reply."
    )
    user_prompt = f"""
    == INSTRUCTION ==
    {retrieved_context}

    == EMAIL TO REPLY TO ==
    {incoming_email}

    == TASK ==
    Draft a polite and professional reply.
    You MUST follow the INSTRUCTION.
    The reply MUST include the link from the INSTRUCTION.
    """

    response = client.chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=200,
        temperature=0.6,
    )

    return response.choices[0].message["content"].strip()

# === API Endpoint ===
@app.route("/generate-reply", methods=["POST"])
def generate_reply():
    data = request.get_json()
    email = data.get("email", "")
    if not email:
        return jsonify({"error": "No email provided"}), 400

    reply = suggest_reply(email)
    return jsonify({"reply": reply})

# === Run ===
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
