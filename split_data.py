import json
from sklearn.model_selection import train_test_split

print("Loading training data...")
with open('training_data.jsonl', 'r') as f:
    data = [json.loads(line) for line in f]

print(f"✓ Loaded {len(data)} examples")

# 80/10/10 split
print("\nSplitting data (80% train, 10% val, 10% test)...")
train, temp = train_test_split(data, test_size=0.2, random_state=42)
val, test = train_test_split(temp, test_size=0.5, random_state=42)

print(f"  Train: {len(train)} examples (80%)")
print(f"  Val:   {len(val)} examples (10%)")
print(f"  Test:  {len(test)} examples (10%)")

# Save splits
print("\nSaving split files...")
for name, dataset in [("train", train), ("val", val), ("test", test)]:
    path = f"{name}_data.jsonl"
    with open(path, 'w', encoding='utf-8') as f:
        for item in dataset:
            f.write(json.dumps(item) + '\n')
    print(f"  ✓ Saved {path} ({len(dataset)} examples)")

print("\n" + "="*50)
print("Data preparation complete!")
print("="*50)
print("\nFiles ready for Google Colab:")
print("  - train_data.jsonl")
print("  - val_data.jsonl")
print("  - test_data.jsonl")
print("\nNext step: Upload to Google Drive and train on Colab!")
