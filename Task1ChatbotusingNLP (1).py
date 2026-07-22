"""
NLP-Based Chatbot
------------------
Upgrades the rule-based chatbot to use real NLP techniques:

  1. Text preprocessing  -> lowercasing, punctuation removal, tokenization,
                            stopword filtering, lightweight stemming
  2. Feature extraction   -> TF-IDF vectorization (unigrams + bigrams)
  3. Intent matching      -> cosine similarity between the user's message
                            and a bank of example phrases for each "intent"
  4. Confidence threshold -> falls back to a generic reply when nothing
                            matches closely enough

No internet access or external NLP corpora (e.g. NLTK downloads) are
required -- everything needed is implemented with scikit-learn, which
gives genuine vector-space NLP instead of simple if/else pattern rules.
"""

import re
import random
import string
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------------
# 1. Text preprocessing utilities
# --------------------------------------------------------------------------

# A small built-in stopword list (avoids needing an NLTK download)
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us",
    "them", "my", "your", "his", "its", "our", "their", "to", "of", "in",
    "on", "at", "for", "with", "about", "do", "does", "did", "can", "could",
    "will", "would", "should", "and", "or", "but", "if", "so", "please",
    "just", "there", "this", "that", "these", "those"
}


def simple_stem(word):
    """A lightweight, rule-based stemmer (no external corpus needed).
    Strips common English suffixes so that e.g. 'joking'/'jokes'/'joked'
    all reduce toward 'joke'. Not as robust as Porter/Snowball, but keeps
    the project self-contained."""
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def preprocess(text):
    """Lowercase -> strip punctuation -> tokenize -> remove stopwords -> stem."""
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [simple_stem(t) for t in tokens if t not in STOPWORDS]
    return " ".join(tokens)


# --------------------------------------------------------------------------
# 2. Intents: each has example training phrases + candidate responses
# --------------------------------------------------------------------------

INTENTS = [
    {
        "tag": "greeting",
        "examples": [
            "hi", "hello", "hey", "good morning", "good evening",
            "what's up", "hey there", "greetings", "howdy"
        ],
        "responses": [
            "Hello! How can I help you today?",
            "Hi there! What's on your mind?",
            "Hey! Great to see you."
        ],
    },
    {
        "tag": "goodbye",
        "examples": [
            "bye", "goodbye", "see you later", "i am leaving", "talk to you later",
            "have to go", "quit", "exit"
        ],
        "responses": [
            "Goodbye! Have a wonderful day!",
            "See you later!",
            "Bye! Come back anytime."
        ],
    },
    {
        "tag": "thanks",
        "examples": [
            "thank you", "thanks a lot", "thanks so much", "i appreciate it",
            "thank you very much"
        ],
        "responses": [
            "You're welcome!",
            "Anytime! Happy to help.",
            "No problem at all!"
        ],
    },
    {
        "tag": "how_are_you",
        "examples": [
            "how are you", "how are you doing", "how do you feel",
            "are you okay", "how's it going"
        ],
        "responses": [
            "I'm just a program, but I'm running smoothly! How about you?",
            "Doing great, thanks for asking!"
        ],
    },
    {
        "tag": "bot_name",
        "examples": [
            "what is your name", "who are you", "what should i call you",
            "your name please"
        ],
        "responses": ["I'm Buddy, your friendly NLP-powered chatbot!"],
    },
    {
        "tag": "time",
        "examples": [
            "what time is it", "tell me the time", "current time",
            "do you know the time"
        ],
        "responses": ["__TIME__"],  # special marker handled dynamically
    },
    {
        "tag": "date",
        "examples": [
            "what is the date today", "today's date", "what day is it",
            "current date"
        ],
        "responses": ["__DATE__"],
    },
    {
        "tag": "joke",
        "examples": [
            "tell me a joke", "make me laugh", "say something funny",
            "know any jokes"
        ],
        "responses": [
            "Why do programmers prefer dark mode? Because light attracts bugs!",
            "Why did the chatbot go to therapy? Too many unresolved queries!"
        ],
    },
    {
        "tag": "help",
        "examples": [
            "help", "what can you do", "how do you work", "what do you do"
        ],
        "responses": [
            "I can chat about greetings, tell you the time/date, "
            "share a joke, and understand your intent using NLP "
            "(TF-IDF + cosine similarity) rather than exact keyword matching."
        ],
    },
    {
        "tag": "weather",
        "examples": [
            "what's the weather", "is it raining", "weather today",
            "how's the weather outside"
        ],
        "responses": [
            "I can't check live weather yet, but I hope it's sunny where you are!"
        ],
    },
]

FALLBACK_RESPONSES = [
    "I'm not sure I understand. Could you rephrase that?",
    "Interesting! Tell me more.",
    "Sorry, I don't have a response for that yet.",
    "Can you elaborate a bit more?",
]

CONFIDENCE_THRESHOLD = 0.25  # below this, we treat it as "no match"


# --------------------------------------------------------------------------
# 3. The chatbot class
# --------------------------------------------------------------------------

class NLPChatbot:
    def __init__(self, bot_name="Buddy"):
        self.bot_name = bot_name
        self.user_name = None

        # Flatten (example_phrase -> intent tag) for training the vectorizer
        self.training_phrases = []
        self.phrase_tags = []
        for intent in INTENTS:
            for example in intent["examples"]:
                self.training_phrases.append(preprocess(example))
                self.phrase_tags.append(intent["tag"])

        # TF-IDF over unigrams + bigrams gives the model a little more
        # context than single-word matching (e.g. "good morning" vs "good").
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.tfidf_matrix = self.vectorizer.fit_transform(self.training_phrases)

        self.intent_by_tag = {intent["tag"]: intent for intent in INTENTS}

    def _detect_name(self, raw_text):
        match = re.search(r"\bmy name is (\w+)", raw_text.lower())
        if match:
            self.user_name = match.group(1).capitalize()
            return f"Nice to meet you, {self.user_name}!"

        if re.search(r"\bwhat is my name\b|\bwhat's my name\b", raw_text.lower()):
            if self.user_name:
                return f"Your name is {self.user_name}!"
            return "I don't think you've told me your name yet."
        return None

    def _resolve_dynamic(self, response):
        if response == "__TIME__":
            return f"The current time is {datetime.now().strftime('%H:%M:%S')}."
        if response == "__DATE__":
            return f"Today's date is {datetime.now().strftime('%B %d, %Y')}."
        return response

    def get_response(self, user_input):
        # Name handling is checked first since it's stateful, not intent-based
        name_reply = self._detect_name(user_input)
        if name_reply:
            return name_reply

        cleaned = preprocess(user_input)
        if not cleaned:
            return random.choice(FALLBACK_RESPONSES)

        user_vec = self.vectorizer.transform([cleaned])
        similarities = cosine_similarity(user_vec, self.tfidf_matrix)[0]

        best_idx = similarities.argmax()
        best_score = similarities[best_idx]

        if best_score < CONFIDENCE_THRESHOLD:
            return random.choice(FALLBACK_RESPONSES)

        matched_tag = self.phrase_tags[best_idx]
        intent = self.intent_by_tag[matched_tag]
        response = random.choice(intent["responses"])
        return self._resolve_dynamic(response)

    def chat(self):
        print(f"{self.bot_name}: Hi! I'm {self.bot_name}, an NLP-powered chatbot. "
              f"Type 'bye' to exit.\n")
        while True:
            user_input = input("You: ")
            if not user_input.strip():
                continue

            response = self.get_response(user_input)
            print(f"{self.bot_name}: {response}")

            cleaned = preprocess(user_input)
            user_vec = self.vectorizer.transform([cleaned]) if cleaned else None
            if user_vec is not None:
                sims = cosine_similarity(user_vec, self.tfidf_matrix)[0]
                if sims.max() >= CONFIDENCE_THRESHOLD:
                    tag = self.phrase_tags[sims.argmax()]
                    if tag == "goodbye":
                        break


if __name__ == "__main__":
    bot = NLPChatbot(bot_name="Buddy")
    bot.chat()