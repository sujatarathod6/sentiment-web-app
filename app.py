# app.py
import streamlit as st
import re
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import nltk
nltk.download('stopwords')

st.title("😊 Sentiment Analysis Web App")
st.write("Type any review, I will tell you Positive or Negative")

user_input = st.text_area("Enter your review here:")

stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub('[^a-z]', ' ', text)
    words = [stemmer.stem(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

if st.button("Check Sentiment"):
    if user_input:
        # Demo logic - tuza trained model ithe yeil
        clean = clean_text(user_input)
        if any(w in clean for w in ['amaz', 'love', 'great', 'best', 'excel', 'good', 'help']):
            st.success("Positive 😊")
        elif any(w in clean for w in ['terribl', 'bad', 'worst', 'poor', 'hate', 'awful']):
            st.error("Negative 😡")
        else:
            st.info("Neutral / Positive")
    else:
        st.warning("Please enter some text!")
