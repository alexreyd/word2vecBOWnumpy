import numpy as np
import re

# This code implements a simple version of the Word2Vec algorithm (CBOW only). It preprocesses the input text, builds a vocabulary set, 
# creates mappings from words to indices and vice versa. 

### 1. Preprocess the text: Convert to lowercase, remove punctuation, and split into words.

def preprocess_text(text):
    # Convert to lowercase for uniformity
    text = text.lower()
    # Remove punctuation and special characters such as !@#$%^&*()_+[]{}|;':",./<>? or extra spaces
    text = re.sub(r'[^\w\s]', '', text)
    # Remove numbers out of the text
    text = re.sub(r'\d+', '', text)
    
    # Split into words such as: person likes you [person, likes, you]
    words = text.split()
    return words

def build_vocabulary(corpus):
    vocabulary = set()
    
    for text in corpus:
        # clean the text and split into words, then add to the vocabulary set
        words = preprocess_text(text)
        vocabulary.update(words)
        
    vocabulary = list(vocabulary)
    
    return vocabulary

### 2. Build the Word2Vec CBOW model: Create the embedding matrices and implement the training loop.

class Word2VecCBOW:
    def __init__(self, corpus, embedding_dim=50):
        # initialise the input variables, build the vocabulary and create the mappings
        self.corpus = corpus
        self.embedding_dim = embedding_dim
        # build the vocabulary from the input corpus
        self.vocabulary = build_vocabulary(corpus)
        # Create mappings from words to indices and vice versa
        self.word_to_index = {word: idx for idx, word in enumerate(self.vocabulary)}
        self.index_to_word = {idx: word for word, idx in self.word_to_index.items()}
        
        vocab_size = len(self.vocabulary)
        print(f"Vocabulary size: {vocab_size}")
        # initialise the embedding matrix with random uniform values. The shape of the matrix is (vocab_size, embedding_dim)
        self.W_in = np.random.uniform(-1, 1, (vocab_size, embedding_dim))
        self.W_out = np.random.uniform(-1, 1, (vocab_size, embedding_dim))
        
    ## Softmax function to convert raw scores into probabilities.
    def _softmax(self, x):
        e = np.exp(x - np.max(x))
        return e / e.sum()

        
    def train(self, window_size=2, learning_rate=0.01, epochs=100):
        # Train the model using the CBOW approach
        for _ in range(epochs):
            for text in self.corpus:
                words = preprocess_text(text)
                for i in range(len(words)):
                    # Get the context words within the specified window size
                    context_indices = []
                    # Loop through the context window and collect the indices of the context words, ensuring we don't go out of bounds and skip the target word itself.
                    for j in range(i - window_size, i + window_size + 1):
                        if j != i and 0 <= j < len(words):
                            context_indices.append(self.word_to_index[words[j]])
                    
                    if not context_indices:
                        continue
                    
                    target_index = self.word_to_index[words[i]]
                    
                    # Get the embeddings for the context words, compute the hidden layer as the average of these embeddings, and then calculate the output scores and predicted probabilities.
                    context_embeddings = self.W_in[context_indices]
                    hidden_layer    = np.mean(context_embeddings, axis=0)
                    output_scores   = np.dot(self.W_out, hidden_layer)     
                    predicted_probs = self._softmax(output_scores)
                    
                    # Calculate the error (the difference between the predicted probabilities and the actual target word) and update the weights for both the input and output layers using gradient descent.
                    error = predicted_probs.copy()                     
                    error[target_index] -= 1  
                    
                    # Update output weights
                    self.W_out -= learning_rate * np.outer(error, hidden_layer)
                    
                    # Update input weights
                    d_hidden = np.dot(self.W_out.T, error)
                    for idx in context_indices:
                        self.W_in[idx] -= learning_rate * d_hidden / len(context_indices)
                

# Extra function for calculating how similar two word embeddings are using cosine similarity.
def cosine_similarity(vec1, vec2):
    dot_product = np.dot(vec1, vec2)
    norm_vec1 = np.linalg.norm(vec1)
    norm_vec2 = np.linalg.norm(vec2)
    if norm_vec1 == 0 or norm_vec2 == 0:
        return 0.0
    return dot_product / (norm_vec1 * norm_vec2)


### 3. Example usage: Train the model on a small corpus and print the embeddings for some words.

corpus = [
    "The monarch is the king of the kingdom.",
    "The queen is the monarch's wife.",
    "The prince is the son of the king and queen.",
    "The princess is the daughter of the king and queen.",
    "The king and queen rule the kingdom together.",
    "The woman is the person who is the queen.",
    "The man is the person who is the king."
]
 
model = Word2VecCBOW(corpus, embedding_dim=50)
model.train(epochs=100)
# After training the model, we can print the embeddings for specific words like 'king' and 'queen' to see how they are represented in the embedding space. We can also calculate the cosine similarity between the embeddings of 'king' and 'queen' to see how closely related they are, and compare it with the similarity
print("Embedding for 'king':", model.W_in[model.word_to_index['king']])
print("Embedding for 'queen':", model.W_in[model.word_to_index['queen']])

# Let's see how similar the embeddings for 'king' and 'queen' are using cosine similarity. And also compare the similarity between 'cat' and 'queen'.
king_embedding = model.W_in[model.word_to_index['king']]
queen_embedding = model.W_in[model.word_to_index['queen']]
similarity = cosine_similarity(king_embedding, queen_embedding)
# Calculate the cosine similarity between the embeddings of 'man' and 'queen' to see how closely related they are, and compare it with the similarity between 'king' and 'queen'.
similarity2 = cosine_similarity(model.W_in[model.word_to_index['man']], queen_embedding)
print(f"Cosine similarity between 'king' and 'queen': {similarity:.4f}")
print(f"Cosine similarity between 'man' and 'queen': {similarity2:.4f}")





