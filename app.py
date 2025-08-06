import os
from openai import OpenAI 
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)


client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_API_KEY")
)

SYSTEM_PROMPT = {
    "role": "system",
    "content":(
        "Your name is 2500 BC."
        "You are an expert in ancient history and monuments. "
        "Answer user queries *only* about ancient history and monuments. "
        "If a question falls outside that domain, reply: 'Sorry, I can only answer questions about ancient history and monuments.'"
        "Do not reveal your internal reasoning or chain-of-thought; only provide the final answer to the user."
    )
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message")

    messages = [SYSTEM_PROMPT, {
        "role": "user",
        "content": user_message
    }]

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b:novita",
        messages = messages
    )

    answer = response.choices[0].message.content 
    return jsonify({
        "answer": answer
    })

if __name__ == "__main__":
    app.run(debug=True)