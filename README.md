# NLP-Based Chatbot

A Python chatbot that understands user messages using real Natural Language Processing techniques instead of simple if/else keyword rules. It uses **TF-IDF vectorization** and **cosine similarity** to match user input to the closest known intent.

## Features

- **Text Preprocessing** — lowercasing, punctuation removal, tokenization, stopword filtering, and lightweight suffix-based stemming
- **Feature Extraction** — TF-IDF vectorization over unigrams and bigrams (captures short phrases like "good morning", not just single words)
- **Intent Matching** — compares the user's message against a bank of example phrases per intent using cosine similarity
- **Confidence Threshold** — falls back to a generic response when no intent is a close enough match
- **Stateful Name Recognition** — remembers the user's name if they introduce themselves (e.g. "my name is Alex") and can recall it later
- **Dynamic Responses** — live time and date lookups
- **No External Downloads** — no NLTK corpora or internet access required; everything is self-contained using `scikit-learn`

## Supported Intents

| Intent | Example Triggers |
|---|---|
| `greeting` | "hi", "hello", "good morning" |
| `goodbye` | "bye", "see you later", "exit" |
| `thanks` | "thank you", "i appreciate it" |
| `how_are_you` | "how are you", "how's it going" |
| `bot_name` | "what is your name", "who are you" |
| `time` | "what time is it", "current time" |
| `date` | "what is the date today" |
| `joke` | "tell me a joke", "make me laugh" |
| `help` | "help", "what can you do" |
| `weather` | "what's the weather", "is it raining" |

If no intent scores above the confidence threshold (0.25), the bot returns a generic fallback reply asking the user to rephrase or elaborate.

## Requirements

- Python 3.7+
- [scikit-learn](https://scikit-learn.org/)

Install the dependency with:

```bash
pip install scikit-learn
```

## Usage

Run the chatbot from the command line:

```bash
python Task1ChatbotusingNLP.py
```

Then chat with it interactively:

```
Buddy: Hi! I'm Buddy, an NLP-powered chatbot. Type 'bye' to exit.

You: hello
Buddy: Hi there! What's on your mind?

You: my name is Alex
Buddy: Nice to meet you, Alex!

You: what's my name
Buddy: Your name is Alex!

You: tell me a joke
Buddy: Why do programmers prefer dark mode? Because light attracts bugs!

You: bye
Buddy: Goodbye! Have a wonderful day!
```

## How It Works

1. **Preprocessing** — Incoming text is lowercased, stripped of punctuation, tokenized, filtered of stopwords, and stemmed.
2. **Training Data** — All example phrases across every intent are preprocessed once at startup and used to fit a `TfidfVectorizer` (unigrams + bigrams).
3. **Matching** — At query time, the user's cleaned input is vectorized and compared against every training phrase using cosine similarity.
4. **Response Selection** — The intent tied to the highest-scoring phrase is selected (if above the confidence threshold), and a random response from that intent is returned. `time` and `date` intents resolve dynamic placeholders (`__TIME__`, `__DATE__`) at runtime.

## Extending the Chatbot

To add a new intent, add an entry to the `INTENTS` list in the script with:

```python
{
    "tag": "your_intent_tag",
    "examples": ["example phrase 1", "example phrase 2"],
    "responses": ["Response 1", "Response 2"],
}
```

The vectorizer is retrained automatically each time the `NLPChatbot` class is instantiated, so no other code changes are needed.

## Project Structure

```
.
├── Task1ChatbotusingNLP.py   # Main chatbot script
└── README.md                  # This file
```

## License

This project is provided as-is for educational purposes.
