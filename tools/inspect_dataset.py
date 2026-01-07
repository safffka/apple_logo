from datasets import load_dataset

ds = load_dataset("PodYapolsky/LogoDet-3K", split="train")
names = ds.features["company_name"].names

apple_ids = [i for i, n in enumerate(names) if "apple" in n.lower()]
print("Apple IDs:", apple_ids)
for i in apple_ids[:20]:
    print(i, names[i])
