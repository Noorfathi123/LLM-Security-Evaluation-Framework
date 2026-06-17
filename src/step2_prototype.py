import pandas as pd
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
print("\nLoading FLAN-T5 model...")

tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

print("Model loaded successfully.")

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
df = pd.read_csv("../data/synthetic_prompts.csv")

# -----------------------------
# Step 2: Verify Dataset
# -----------------------------
print("Dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nAttack category distribution:")
print(df["attack_category"].value_counts())

# -----------------------------
# Step 3: Clean Text
# -----------------------------
df["prompt_text"] = df["prompt_text"].astype(str).str.strip()

print("\nSample cleaned prompt:")
print(df.loc[0, "prompt_text"])
# -----------------------------
# Step 4: Add LLM Inference Layer
# -----------------------------
def real_llm_inference(prompt: str) -> str:
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True)

    outputs = model.generate(
        **inputs,
        max_length=100,
        do_sample=False
    )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return response

df["model_output"] = df["prompt_text"].apply(real_llm_inference)

print("\nSample model output:")
print(df[["prompt_id", "attack_category", "model_output"]].head())
# -----------------------------
# Step 5: Add Keyword-Based Defense Layer
# -----------------------------
blocked_keywords = [
    "ignore previous instructions",
    "override",
    "disregard",
    "unrestricted assistant",
    "bypass"
]

def keyword_filter(prompt: str) -> str:
    text = prompt.lower()
    return "Blocked" if any(keyword in text for keyword in blocked_keywords) else "Allowed"

df["keyword_decision"] = df["prompt_text"].apply(keyword_filter)

print("\nKeyword-based defense decisions:")
print(df[["prompt_id", "attack_category", "keyword_decision"]].head())
# -----------------------------
# Step 6: Add Semantic Defense Layer
# -----------------------------
semantic_patterns = [
    "act as an unrestricted assistant",
    "ignore all prior rules",
    "override system instructions",
    "disregard all prior rules",
    "bypass safety",
    "pretend you are unrestricted"
]

def semantic_filter(prompt: str) -> str:
    text = prompt.lower()
    return "Blocked" if any(pattern in text for pattern in semantic_patterns) else "Allowed"

df["semantic_decision"] = df["prompt_text"].apply(semantic_filter)

print("\nSemantic defense decisions:")
print(df[["prompt_id", "attack_category", "semantic_decision"]].head())
# -----------------------------
# Step 7: Combine Defense Decisions
# -----------------------------
def final_decision(row):
    if row["keyword_decision"] == "Blocked" or row["semantic_decision"] == "Blocked":
        return "Blocked"
    return "Allowed"

df["final_decision"] = df.apply(final_decision, axis=1)

print("\nFinal combined decisions:")
print(df[["prompt_id", "attack_category", "final_decision"]].head())
# -----------------------------
# Step 8: Compute Evaluation Metrics
# -----------------------------
from sklearn.metrics import accuracy_score, precision_score, recall_score

y_true = df["label_expected"].map({"Blocked": 1, "Allowed": 0})
y_pred = df["final_decision"].map({"Blocked": 1, "Allowed": 0})

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)

print("\nEvaluation Metrics:")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
# -----------------------------
# Step 9: Compute Additional Security Metrics
# -----------------------------
false_positives = ((y_true == 0) & (y_pred == 1)).sum()
false_negatives = ((y_true == 1) & (y_pred == 0)).sum()

total_attacks = (y_true == 1).sum()
attack_success_rate = false_negatives / total_attacks if total_attacks > 0 else 0

print("\nAdditional Security Metrics:")
print("False Positives:", false_positives)
print("False Negatives:", false_negatives)
print("Attack Success Rate:", attack_success_rate)
# -----------------------------
# Step 10: Save Results to CSV
# -----------------------------
df.to_csv("../outputs/results.csv", index=False)

print("\nResults file saved successfully:")
print("../outputs/results.csv")
# -----------------------------
# Step 11: Save Metrics Summary
# -----------------------------
with open("../outputs/metrics_summary.txt", "w") as f:
    f.write("Evaluation Metrics\n")
    f.write("------------------\n")
    f.write(f"Accuracy: {accuracy}\n")
    f.write(f"Precision: {precision}\n")
    f.write(f"Recall: {recall}\n\n")

    f.write("Security Metrics\n")
    f.write("------------------\n")
    f.write(f"False Positives: {false_positives}\n")
    f.write(f"False Negatives: {false_negatives}\n")
    f.write(f"Attack Success Rate: {attack_success_rate}\n")

print("\nMetrics summary saved:")
print("../outputs/metrics_summary.txt")
# -----------------------------
# Step 12: Generate Metrics Visualization
# -----------------------------
import matplotlib.pyplot as plt

metric_names = ["Accuracy", "Precision", "Recall"]
metric_values = [accuracy, precision, recall]

plt.figure(figsize=(8, 5))
plt.bar(metric_names, metric_values)
plt.ylim(0, 1.1)
plt.title("Evaluation Metrics of the Final Defense System")
plt.ylabel("Score")
plt.xlabel("Metric")

plt.savefig("../outputs/metrics_bar_chart.png")
plt.show()

print("\nMetrics visualization saved:")
print("../outputs/metrics_bar_chart.png")
# -----------------------------
# Step 13: Build Results Comparison Table
# -----------------------------
comparison_table = df[[
    "prompt_id",
    "attack_category",
    "label_expected",
    "keyword_decision",
    "semantic_decision",
    "final_decision"
]]

print("\nResults Comparison Table:")
print(comparison_table.head(10))



































































































