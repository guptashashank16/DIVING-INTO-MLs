text = """
I love coding
I love Python
I love AI
I enjoy coding
I enjoy Python
"""
words = text.lower().split()
from collections import defaultdict

unigram_counts = defaultdict(int)
bigram_counts = defaultdict(int)

for i in range(len(words) - 1):

    current_word = words[i]
    next_word = words[i + 1]

    unigram_counts[current_word] += 1

    bigram_counts[(current_word, next_word)] += 1

print(dict(unigram_counts))
print("          ")
print(dict(bigram_counts)) 



def bigram_probability(word1, word2):

    bigram_count = bigram_counts[(word1, word2)]

    unigram_count = unigram_counts[word1]

    return bigram_count / unigram_count


def predict_next_word(current_word):

    candidates = {
        next_word: count
        for (word, next_word), count in bigram_counts.items()
        if word == current_word
    }

    if not candidates:
        return None

    return max(candidates, key=candidates.get)