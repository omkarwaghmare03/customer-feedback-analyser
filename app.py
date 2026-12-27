import pandas as pd
import streamlit as st
from analyzer import analyse, summarise

st.title("Customer feedback analyser")
file = st.file_uploader("Upload a CSV with a 'review' column", type="csv")
typed = st.text_area("Or type reviews, one per line")

if st.button("Analyse reviews"):
    reviews = [r.strip() for r in typed.splitlines() if r.strip()]
    if file:
        data = pd.read_csv(file)
        if "review" not in data.columns:
            st.error("The CSV needs a column named 'review'.")
            st.stop()
        reviews += data["review"].dropna().astype(str).tolist()
    if not reviews:
        st.warning("Add at least one review.")
        st.stop()
    results = [analyse(r) for r in reviews]
    table = pd.DataFrame(results)
    for col in ["positive_points", "negative_points"]:
        table[col] = table[col].str.join(", ")
    st.dataframe(table)
    st.subheader("Overall sentiment")
    st.bar_chart(table.sentiment.value_counts())
    complaints, topics, actions = summarise(results)
    st.subheader("Common complaints")
    st.write(complaints if len(complaints) else "No complaints found.")
    st.subheader("Frequent topics")
    st.write(topics)
    st.subheader("Recommendations")
    for action in actions:
        st.write("- " + action)
    st.download_button("Download results", table.to_csv(index=False), "results.csv")
