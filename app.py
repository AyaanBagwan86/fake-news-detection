import html
import re
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import joblib
import numpy as np
import requests
import streamlit as st
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from clean import clean_text

st.set_page_config(page_title="News Check", page_icon="🔎", layout="wide")

st.markdown("""<style>
.stApp {background: radial-gradient(circle at top, #1b2940, #0f1726 60%); color: #e8eef7;}
.block-container {max-width: 1050px;}
.hero {text-align: center; padding: 1rem 0 1.5rem;}
.hero h1 {font-size: clamp(1.9rem, 4vw, 3rem); color: #fff;}
.hero p {color: #9fb0c6; font-size: 1.1rem;}
.stButton button[kind="primary"] {background: #06b6d4; border: 0; color: #04202a; font-weight: 700;}
.words span {display: inline-block; margin: 3px; padding: 3px 10px; border-radius: 6px;}
.fake span {background: #4a1f2a; color: #ff8a8a;}
.real span {background: #123d33; color: #6ee7b7;}
</style>
<div class="hero"><h1>Check the news before you share it</h1>
<p>Search published fact-checks and recent coverage in one place.</p></div>""",
            unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


@st.cache_data(ttl=900, show_spinner=False)
def fact_checks(query):
    r = requests.get(
        "https://factchecktools.googleapis.com/v1alpha1/claims:search",
        params={"query": query, "languageCode": "en", "pageSize": 5},
        headers={"X-Goog-Api-Key": st.secrets["FACTCHECK_API_KEY"]},
        timeout=15)
    r.raise_for_status()
    return r.json().get("claims", [])


@st.cache_data(ttl=900, show_spinner=False)
def coverage(query):
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query)
             if len(w) > 2 and w.lower() not in ENGLISH_STOP_WORDS][:6]
    r = requests.get(
        "https://news.google.com/rss/search",
        params={"q": " ".join(words) + " when:30d",
                "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
        timeout=20)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [{"title": i.findtext("title", ""), "url": i.findtext("link", ""),
             "source": i.findtext("source", "Open"),
             "date": i.findtext("pubDate", "")[:16]}
            for i in root.findall("./channel/item")[:8]]


def search_results(query):
    left, right = st.columns(2)
    with left:
        st.subheader("Published fact-checks")
        try:
            claims = fact_checks(query)
            if not claims:
                st.warning("Not verified: no published fact-check found.")
            for c in claims:
                for review in c.get("claimReview", []):
                    with st.container(border=True):
                        st.text(c.get("text", ""))
                        st.text("Rating: " + review.get("textualRating", "Not given"))
                        name = review.get("publisher", {}).get("name", "source")
                        st.link_button(f"Read at {name}", review.get("url", ""))
            if claims:
                st.caption("Some results may be about a related claim, not yours.")
        except (requests.RequestException, KeyError, ValueError):
            st.error("Fact-check search failed. Check your API key and internet.")
    with right:
        st.subheader("Recent coverage")
        try:
            articles = coverage(query)
            if not articles:
                st.info("No coverage found. This does not prove it is false.")
            for a in articles:
                with st.container(border=True):
                    st.text(a["title"])
                    st.caption(a["date"])
                    st.link_button(f"Read at {a['source']}", a["url"])
            if articles:
                st.caption("Coverage alone does not prove a claim is true.")
        except (requests.RequestException, ET.ParseError):
            st.info("News search is unavailable right now. Try again.")


def style_report(article):
    text = clean_text(article)
    if len(text.split()) < 50:
        st.warning("Paste at least 50 English words for a style score.")
        return
    model = load_model()
    fake, real = model.predict_proba([text])[0]
    st.subheader("Writing-style result")
    if fake > real:
        st.error(f"Resembles fake-news writing ({fake:.0%})")
    else:
        st.success(f"Resembles real-news writing ({real:.0%})")
    st.progress(float(fake), text="Fake-style score")
    st.caption("This judges writing style, not whether the facts are true.")

    tfidf = model.named_steps["tfidf"]
    coef = np.mean([c.estimator.coef_[0] for c in
                    model.named_steps["clf"].calibrated_classifiers_], axis=0)
    scores = tfidf.transform([text]).toarray()[0] * coef
    names = tfidf.get_feature_names_out()
    order = scores.argsort()
    for title, css, picks, sign in [
            ("Words pushing towards fake", "fake", order[:10], -1),
            ("Words pushing towards real", "real", order[::-1][:10], 1)]:
        chips = "".join(f"<span>{html.escape(names[i])}</span>"
                        for i in picks if scores[i] * sign > 0)
        st.markdown(f"**{title}**<div class='words {css}'>{chips}</div>",
                    unsafe_allow_html=True)


tab1, tab2, tab3 = st.tabs(["Headline or link", "Article text", "How to check news"])

with tab1:
    query = st.text_input("Paste a headline or article link (English)")
    if st.button("Check news", type="primary") and query.strip():
        query = query.strip()
        if query.startswith(("http://", "https://")):
            url = urlparse(query)
            slug = url.path.rstrip("/").split("/")[-1]
            query = " ".join(w for w in re.split(r"[-_.]", slug)
                             if w.isalpha() and w not in ("html", "cms"))
            st.text(f"Website: {url.netloc}")
            st.text(f"Searching for: {query}")
        if len(query) < 4:
            st.warning("That link has no readable headline. Type the headline instead.")
        else:
            with st.spinner("Checking..."):
                search_results(query)

with tab2:
    article = st.text_area("Paste the full article", height=220)
    if st.button("Analyze writing style", type="primary"):
        style_report(article)

with tab3:
    st.write("Check the date, find the original source and compare trusted outlets. "
             "If nothing confirms a claim, don't forward it.")