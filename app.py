from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from transformers import pipeline
import torch

app = Flask(__name__)
CORS(app)

# ====================== LOAD MODEL ======================
print("⏳ Loading fine-tuned BERT model...")
classifier = pipeline(
    "text-classification",
    model="./model",
    device=0 if torch.cuda.is_available() else -1
)

# Response templates
RESPONSES = {
    "greeting": "Hello! How can I assist you today?",
    "order_status": "I'd be happy to help track your order. Please share your order number.",
    "product_info": "Sure! Let me provide you with the details of that product.",
    "complaint": "I'm really sorry to hear that. Let me help resolve this issue for you.",
    "refund_request": "I understand. I'll guide you through the refund process step by step.",
    "farewell": "Thank you for chatting with us! Have a great day! 😊"
}

# ====================== BEAUTIFUL CHAT UI ======================
CHAT_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Customer Service</title>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
        body { font-family: 'Inter', sans-serif; margin:0; background: #0f172a; color: white; }
        .chat-container { max-width: 800px; margin: 40px auto; background: #1e2937; border-radius: 20px; box-shadow: 0 20px 40px rgba(0,0,0,0.3); overflow: hidden; height: 85vh; display: flex; flex-direction: column; }
        .header { background: #1e40af; padding: 20px; text-align: center; font-size: 22px; font-weight: 600; }
        .messages { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 15px; background: #0f172a; }
        .message { max-width: 75%; padding: 14px 18px; border-radius: 20px; line-height: 1.4; }
        .user { align-self: flex-end; background: #3b82f6; color: white; border-bottom-right-radius: 4px; }
        .bot { align-self: flex-start; background: #334155; border-bottom-left-radius: 4px; }
        .input-area { padding: 20px; background: #1e2937; display: flex; gap: 10px; }
        input { flex: 1; padding: 16px; border: none; border-radius: 50px; font-size: 16px; background: #334155; color: white; }
        button { background: #3b82f6; color: white; border: none; width: 55px; height: 55px; border-radius: 50%; font-size: 24px; cursor: pointer; }
        .typing { font-style: italic; color: #64748b; font-size: 14px; padding-left: 10px; }
    </style>
</head>
<body>
    <div class="chat-container">
        <div class="header">🤖 AI Customer Service Assistant</div>
        <div class="messages" id="messages"></div>
        <div class="input-area">
            <input type="text" id="userInput" placeholder="Type your message here..." onkeypress="if(event.key==='Enter') sendMessage()">
            <button onclick="sendMessage()">↑</button>
        </div>
    </div>

    <script>
        let messages = [];

        function addMessage(text, sender) {
            const msgDiv = document.getElementById("messages");
            const msg = document.createElement("div");
            msg.className = `message ${sender}`;
            msg.innerHTML = text;
            msgDiv.appendChild(msg);
            msgDiv.scrollTop = msgDiv.scrollHeight;
        }

        async function sendMessage() {
            const input = document.getElementById("userInput");
            const text = input.value.trim();
            if (!text) return;

            addMessage(text, "user");
            input.value = "";

            // Show typing indicator
            const typing = document.createElement("div");
            typing.className = "typing";
            typing.id = "typing";
            typing.textContent = "AI is typing...";
            document.getElementById("messages").appendChild(typing);
            document.getElementById("messages").scrollTop = document.getElementById("messages").scrollHeight;

            try {
                const res = await fetch("/chat", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ query: text })
                });
                const data = await res.json();

                // Remove typing indicator
                const typingEl = document.getElementById("typing");
                if (typingEl) typingEl.remove();

                addMessage(data.response, "bot");
            } catch (e) {
                const typingEl = document.getElementById("typing");
                if (typingEl) typingEl.remove();
                addMessage("Sorry, I couldn't connect. Please try again.", "bot");
            }
        }

        // Welcome message
        window.onload = () => {
            addMessage("Hello! I'm your AI assistant. How can I help you today?", "bot");
        };
    </script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(CHAT_HTML)

@app.route("/chat", methods=["POST", "OPTIONS"])
def chat():
    if request.method == "OPTIONS":
        return jsonify({}), 200

    try:
        data = request.get_json()
        query = data.get("query", "").strip()

        if not query:
            return jsonify({"error": "Query is required"}), 400

        result = classifier(query)[0]
        intent = result["label"]
        confidence = round(float(result["score"]), 4)

        response_text = RESPONSES.get(intent, "I'm sorry, I didn't understand that. Could you please rephrase?")

        return jsonify({
            "intent": intent,
            "confidence": confidence,
            "response": response_text
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🚀 Full AI Chatbot with Beautiful UI is ready!")
    print("Open this link in your browser:")
    print("   👉 http://localhost:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)