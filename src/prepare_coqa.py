from datasets import load_dataset
import json

coqa = load_dataset("stanfordnlp/coqa")["validation"]

with open("../data/coqa_val.jsonl", "a+", encoding = "utf-8") as f:
    for d in coqa:
        for (Q, A) in zip(d["questions"], d["answers"]["input_text"]):
            entry = {
                "prompt": d["story"] + "\nQ:" + Q + "\nA:",
                "answer": A,
            }
            f.write(json.dumps(entry) + '\n')



