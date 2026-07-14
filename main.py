import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


from app.prompt import build_prompt
from app.generate import generate
from app.retrieve import search


# Retrieval + Generation


query = "what is FIFA world cup"

results = search(query, k=3)


prompt = build_prompt(query, results)

answer = generate(prompt)

print("\nAnswer:\n")
print(answer)