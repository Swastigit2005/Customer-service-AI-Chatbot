from transformers import pipeline

classifier = pipeline("text-classification", model="./model")

def predict(query):
    result = classifier(query)[0]
    print(f"Query: {query}")
    print(f"Intent: {result['label']} (Confidence: {result['score']:.4f})")
    print("-" * 50)

# Test examples
if __name__ == "__main__":
    test_queries = [
        "Where is my order?",
        "I want my money back",
        "Tell me about your headphones",
        "This product is terrible"
    ]
    for q in test_queries:
        predict(q)