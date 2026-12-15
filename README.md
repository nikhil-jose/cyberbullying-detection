# Cyberbullying Comment Detection

A small machine learning project that checks whether a comment is harmful or normal. The comment is converted to numbers using TF-IDF and a Logistic Regression model predicts the result. The interface is made with Streamlit.

## Files
- `cyberbullying_app.py` - trains the model and runs the web app
- `comments.csv` - sample dataset with two columns, `comment` and `label` (1 = harmful, 0 = normal)
- `requirements.txt` - libraries needed

## How to run
```
pip install -r requirements.txt
streamlit run cyberbullying_app.py
```

Type a comment in the box and click Check to see the result. The accuracy on the test data is shown at the top.

## Note
The dataset is small and was made for practice, so the model will not catch every kind of harmful comment. To get better results, replace `comments.csv` with a bigger dataset that has the same two column names.

## Built with
Python, Pandas, Scikit-learn, Streamlit
