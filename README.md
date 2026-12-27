# Intelligent Customer Feedback Analyser

## 1. Problem statement
An online business gets hundreds of reviews. Reading each one is slow, so it needs sentiment, topics, complaints and recommendations automatically.

## 2. Dataset
`training_data.csv` has 36 hand-written labelled phrases. `reviews.csv` has 8 sample reviews. All are made up for this demo.

## 3. Proposed solution
Reviews -> split into parts -> sentiment model -> topic keywords -> summary and recommendations (Streamlit).

## 4. Run it
    pip install -r requirements.txt
    streamlit run app.py
Upload `reviews.csv` or type reviews.

## 5. Analysed reviews (actual output)
| Review | Sentiment | Positive | Negative |
|---|---|---|---|
| Delivery late, quality excellent | Mixed | Quality | Delivery |
| Great fabric and fit, love it | Positive | Quality | - |
| Box damaged, support never replied | Negative | - | Packaging, support |
| Too expensive, app crashes | Negative | - | Price, app and payment |
| Ordered Monday, it is okay | Neutral | - | - |
| Fast delivery, good packaging | Positive | Delivery, packaging | - |
| Refund pending, bad experience | Negative | - | Refunds |
| Works well, but price is high | Positive (wrong, should be Mixed) | Price | - |

7 of these 8 are correct. This is a small demo check, not a reliable accuracy score.

Recommendations are chosen from a fixed list for the most frequent complaint topics (top three).

## 6. How sentiment analysis works
Each review is split at punctuation and words such as "but" and "and". TF-IDF turns each part into numbers that give more weight to distinctive words. Logistic Regression, trained on the labelled phrases, predicts positive, negative or neutral. A review with both positive and negative parts is marked Mixed.

## 7. Limitation
The training set is very small, so unfamiliar wording can be misread: "the price is high" was marked positive. Sarcasm and non-English reviews are also likely to fail. More labelled real reviews, or an LLM API, would help.
