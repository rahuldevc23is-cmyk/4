!pip install gensim transformers

import gensim.downloader as api
from transformers import pipeline

m = api.load("glove-wiki-gigaword-100")

word = "beautiful"
print("Similar words:", m.most_similar(word, topn=5))

gen = pipeline("text-generation", model="gpt2")
print(gen("Describe a beautiful sunset.", max_length=30)[0]["generated_text"])
