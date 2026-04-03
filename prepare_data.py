import pandas as pd
import json
import os

# Load CSV
csv_path = 'customer-support-llm-chatbot-training-dataset/data/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv'

print("Loading Bitext dataset...")
df = pd.read_csv(csv_path)

print(f"✓ Loaded {len(df)} rows from CSV")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Convert to training format
training_data = []

print("\nConverting to training format...")
for idx, row in df.iterrows():
    # Create message pair
    message_pair = {
        "messages": [
            {
                "role": "user",
                "content": row['instruction']
            },
            {
                "role": "assistant",
                "content": row['response']
            }
        ]
    }
    training_data.append(message_pair)
    
    if (idx + 1) % 5000 == 0:
        print(f"  Processed {idx + 1} rows...")

# Save as JSONL
output_path = 'training_data.jsonl'
print(f"\nSaving to {output_path}...")
with open(output_path, 'w', encoding='utf-8') as f:
    for item in training_data:
        f.write(json.dumps(item) + '\n')

print(f"✓ Successfully created {output_path}")
print(f"✓ Total training examples: {len(training_data)}")

# Save metadata
metadata = {
    "total_examples": len(training_data),
    "categories": df['category'].nunique(),
    "intents": df['intent'].nunique(),
    "source": "Bitext Customer Support Dataset",
    "avg_instruction_length": df['instruction'].str.len().mean(),
    "avg_response_length": df['response'].str.len().mean()
}

with open('dataset_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"✓ Metadata saved to dataset_metadata.json")
print(f"\nDataset Statistics:")
print(f"  Categories: {metadata['categories']}")
print(f"  Intents: {metadata['intents']}")
print(f"  Avg Query Length: {metadata['avg_instruction_length']:.0f} chars")
print(f"  Avg Response Length: {metadata['avg_response_length']:.0f} chars")
