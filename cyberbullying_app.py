import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# comments.csv should have two columns:
# comment -> the text
# label   -> 1 if cyberbullying, 0 if normal
data = pd.read_csv("comments.csv")
data = data.dropna()

# convert text to numbers
vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X = vectorizer.fit_transform(data["comment"])
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

# streamlit part
st.title("Cyberbullying Comment Detection")
st.write("Model accuracy on test data:", round(accuracy * 100, 2), "%")

user_comment = st.text_area("Enter a comment")

if st.button("Check"):
    if user_comment.strip() == "":
        st.warning("Please type a comment first.")
    else:
        vec = vectorizer.transform([user_comment])
        result = model.predict(vec)[0]
        if result == 1:
            st.error("This comment looks harmful / cyberbullying.")
        else:
            st.success("This comment looks normal.")
