import streamlit as st
import re
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords, movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')
nltk.download('movie_reviews')
nltk.download('punkt')

st.title("😊 Sentiment Analysis Web App")
st.write("Type any review, I will tell you Positive or Negative")

user_input = st.text_area("Enter your review here:")
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))
slang = {"u":"you","ur":"your","dont":"do not","cant":"can not"}

def clean_text(text):
    text = text.lower()
    for k,v in slang.items():
        text = text.replace(k, v)
    text = re.sub('[^a-z]', ' ', text)
    words = [stemmer.stem(w) for w in text.split() if w not in stop_words]
    return ' '.join(words)

@st.cache_resource
def load_model():
    texts, labels = [], []
    for fileid in movie_reviews.fileids():
        cat = movie_reviews.categories(fileid)[0]
        label = 1 if cat == 'pos' else 0
        text = ' '.join(movie_reviews.words(fileid))
        texts.append(clean_text(text))
        labels.append(label)
    # extra real review examples taaki stupid, foolish, happy jaise words bhi seekhe
    extra = [
            extra = [
        ("i am very happy love this great amazing excellent", 1),
        ("best movie ever wonderful fantastic love it", 1),
        ("this is awesome brilliant superb performance", 1),
        ("i love this product it is good and helpful", 1),
        ("amazing experience great service very happy", 1),
        ("wonderful movie excellent acting love story", 1),
        ("best day ever feeling happy and proud", 1),
        ("great work excellent result very good", 1),
        ("i am so happy today is amazing", 1),
        ("lovely place beautiful and peaceful great", 1),
        ("fantastic movie best ever loved it", 1),
        ("good product quality is excellent and useful", 1),
        ("happy birthday you are great and lovely", 1),
        ("amazing food tasty and wonderful service", 1),
        ("excellent performance brilliant and superb", 1),
        ("love this song great music amazing voice", 1),
        ("very good nice excellent happy feeling", 1),
        ("best teacher helpful kind and great", 1),
        ("wonderful day happy and amazing time", 1),
        ("great phone camera is superb and good", 1),
        ("i feel happy excited and love it", 1),
        ("amazing app very helpful and good", 1),
        ("fantastic experience best and excellent", 1),
        ("lovely weather beautiful day happy mood", 1),
        ("superb movie great story excellent ending", 1),
        ("stupid foolish idiot hate bad worst", 0),
        ("you lost your mind stupid fellow foolish activities", 0),
        ("this movie is terrible boring waste worst", 0),
        ("i hate this product bad quality useless", 0),
        ("worst experience ever pathetic and horrible", 0),
        ("stupid teacher foolish and boring lecture", 0),
        ("angry sad frustrated terrible day", 0),
        ("disgusting food horrible service bad taste", 0),
        ("useless phone bad camera worst product", 0),
        ("i hate you stupid and foolish fellow", 0),
        ("terrible acting boring movie waste time", 0),
        ("poor quality bad service worst experience", 0),
        ("awful movie dreadful and pathetic story", 0),
        ("dont be foolish stupid activities stop", 0),
        ("very bad worst and terrible result", 0),
        ("hate this song boring and awful music", 0),
        ("sad angry unhappy terrible feeling", 0),
        ("foolish decision stupid mistake bad choice", 0),
        ("horrible weather bad day sad mood", 0),
        ("useless app buggy and bad", 0),
        ("pathetic performance worst and poor", 0),
        ("disgusting place dirty and horrible", 0),
        ("stupid question foolish answer bad", 0),
        ("worst teacher boring and useless class", 0),
        ("terrible food awful taste hate it", 0),
    ]
    ]
    for t,l in extra:
        texts.append(clean_text(t))
        labels.append(l)
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    model = LogisticRegression(max_iter=1000)
    model.fit(X, labels)
    return vectorizer, model

if st.button("Check Sentiment"):
    if user_input:
        vectorizer, model = load_model()
        clean = clean_text(user_input)
        pred = model.predict(vectorizer.transform([clean]))[0]
        conf = model.predict_proba(vectorizer.transform([clean]))[0].max() * 100
        if pred == 1:
            st.success(f"Positive 😊 - {conf:.1f}% confidence")
        else:
            st.error(f"Negative 😡 - {conf:.1f}% confidence")
    else:
        st.warning("Please enter some text!")
