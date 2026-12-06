"""Turn text into vectors with TF-IDF, written by hand with NumPy.

TF  (term frequency)     = how many times a word appears in this text.
IDF (inverse doc freq.)  = how rare the word is across all chunks.
A word that is frequent here but rare elsewhere gets a big weight.

Every vector is scaled to length 1, so the dot product of two vectors
is their cosine similarity.
"""

import re

import numpy as np

# Very common English words that carry no meaning for search.
STOP_WORDS = set("""
a an and are as at be by can do does for from has have how i if in into is it its
of on or so that the their then there these this to was we what when where which
who why will with you your not no but all any each also than them they our
""".split())


def tokenize(text):
    """Lower-case the text and return its useful words.

    A very light stemming step drops a final "s" so "pages" matches "page".
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    words = [w for w in words if len(w) > 1 and w not in STOP_WORDS]
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words]


class TfidfEmbedder:
    def fit(self, texts):
        """Learn the vocabulary and the IDF weight of every word."""
        doc_words = [set(tokenize(t)) for t in texts]
        vocabulary = sorted(set().union(*doc_words))
        self.word_index = {word: i for i, word in enumerate(vocabulary)}

        # Count in how many texts each word appears.
        doc_count = np.zeros(len(vocabulary))
        for words in doc_words:
            for word in words:
                doc_count[self.word_index[word]] += 1

        n = len(texts)
        self.idf = np.log((1 + n) / (1 + doc_count)) + 1
        return self

    @property
    def dim(self):
        return len(self.word_index)

    def embed(self, text):
        """Return the unit-length TF-IDF vector of one text.

        If none of its words are in the vocabulary the vector is all zeros:
        that means the text has no usable embedding.
        """
        vector = np.zeros(self.dim)
        for word in tokenize(text):
            if word in self.word_index:
                vector[self.word_index[word]] += 1

        vector = vector * self.idf
        length = np.linalg.norm(vector)
        if length == 0:
            return vector
        return vector / length

    def embed_many(self, texts):
        return np.array([self.embed(t) for t in texts])


def keywords(text):
    """The distinct useful words of a text, in the order they appear."""
    return list(dict.fromkeys(tokenize(text)))

