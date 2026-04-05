import os
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset, DatasetDict
from transformers import BertTokenizer, BertForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
import torch

# ====================== REAL ELECTRONICS DATA ======================
if not os.path.exists("customer_data.csv"):
    print("Creating rich electronics customer dataset...")
    
    data = {
        "text": [
            # Greetings
            "Hi", "Hello", "Good morning", "Hey", "Hi I need help with a product",
            # Order Status
            "Where is my order?", "Track my order", "When will my phone arrive?", 
            "Order status", "I haven't received my laptop yet",
            # Product Info
            "Tell me about iPhone 16", "Specs of Samsung Galaxy S25", "Details of MacBook Air M3",
            "Camera quality of Pixel 9", "Battery life of Galaxy Watch 7",
            # Recommendations
            "Best smartphone under 50000", "Recommend a good laptop for coding",
            "Best laptop for students", "Best phone for photography", 
            "Suggest a gaming laptop under 1 lakh", "Best earbuds under 5000",
            # Price
            "Price of iPhone 16", "How much is MacBook Pro?", "Cost of Samsung S25",
            "What is the price of Dell XPS 14?",
            # Comparison
            "iPhone 16 vs Samsung S25", "MacBook Air vs Dell XPS", 
            "Compare Pixel 9 and iPhone 16",
            # Technical Support
            "My phone is not charging", "Laptop screen flickering", "Battery drains fast",
            "WiFi not working", "How to reset my watch?",
            # Complaints & Refund
            "Product arrived damaged", "I want a refund", "This phone is defective",
            "Please process my return", "Very bad experience",
            # Farewell
            "Thank you", "Goodbye", "That's all"
        ],
        "intent": [
            "greeting","greeting","greeting","greeting","greeting",
            "order_status","order_status","order_status","order_status","order_status",
            "product_info","product_info","product_info","product_info","product_info",
            "recommendation","recommendation","recommendation","recommendation","recommendation","recommendation",
            "price_inquiry","price_inquiry","price_inquiry","price_inquiry",
            "comparison","comparison","comparison",
            "technical_support","technical_support","technical_support","technical_support","technical_support",
            "complaint","complaint","refund_request","refund_request","complaint",
            "farewell","farewell","farewell"
        ]
    }

    df = pd.DataFrame(data)
    df.to_csv("customer_data.csv", index=False)

df = pd.read_csv("customer_data.csv")
print(f"✅ Loaded {len(df)} real customer examples")

# Label encoding
label_list = sorted(df["intent"].unique())
label2id = {label: i for i, label in enumerate(label_list)}
id2label = {i: label for label, i in label2id.items()}

df["label"] = df["intent"].map(label2id)

print(f"Intents: {label_list}")

# ====================== FIXED TRAIN-TEST SPLIT ======================
# Important fix for small datasets
test_size = 0.25 if len(df) >= 40 else 0.3

train_df, val_df = train_test_split(
    df, 
    test_size=test_size, 
    stratify=df["label"], 
    random_state=42
)

print(f"Train samples: {len(train_df)} | Validation samples: {len(val_df)}")

# ====================== DATASET & MODEL ======================
dataset = DatasetDict({
    "train": Dataset.from_pandas(train_df[["text", "label"]]),
    "validation": Dataset.from_pandas(val_df[["text", "label"]])
})

model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)

def preprocess(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

tokenized_datasets = dataset.map(preprocess, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

model = BertForSequenceClassification.from_pretrained(
    model_name, 
    num_labels=len(label_list),
    id2label=id2label,
    label2id=label2id
)

# ====================== TRAINING ======================
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=8,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    fp16=torch.cuda.is_available(),
)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    return {"accuracy": (predictions.argmax(axis=1) == labels).mean()}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("🚀 Starting training on electronics data...")
trainer.train()

model.save_pretrained("./model")
tokenizer.save_pretrained("./model")
print("✅ Training Completed Successfully!")
print(f"Supported Intents: {label_list}")