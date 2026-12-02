from gensim.models import KeyedVectors

model = KeyedVectors.load_word2vec_format(
    "sandbox/vectors.txt",
    binary=False
)

print("Vocabulary size:", len(model))
print("Vector dimension:", model.vector_size)

word = "computer"

if word in model:
    print(f"\nSimilar words to '{word}':")

    for similar_word, score in model.most_similar(
        word,
        topn=10
    ):
        print(f"{similar_word:20s} {score:.4f}")