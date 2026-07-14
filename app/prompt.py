def build_prompt(query, results):

    contexts = [result["chunk"]["text"] for result in results]
    context = "\n\n".join(contexts)

    prompt = f"""
You are a question-answering assistant.

Rules:
- Answer ONLY using the provided context.
- Do NOT use your own knowledge.
- Do NOT make up facts.
- If the answer is not explicitly in the context, reply exactly:
I don't know.

Context:
{context}

Question:
{query}

Answer:
"""

    return prompt