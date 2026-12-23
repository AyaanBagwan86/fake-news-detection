import re
import pandas as pd

def clean_text(text):
    text = str(text)
    # remove source clues that let the model "cheat"
    text = re.sub(r"^.{0,100}?\(reuters\)\s*-\s*", "", text, flags=re.I)
    text = re.sub(r"featured image.*$", "", text, flags=re.I | re.S)
    text = re.sub(r"reuters", " ", text, flags=re.I)
    # remove links, symbols and extra spaces
    text = re.sub(r"http\S+|www\.\S+|pic\.twitter\.com/\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text).lower()
    return " ".join(text.split())

if __name__ == "__main__":
    fake = pd.read_csv("data/Fake.csv")
    true = pd.read_csv("data/True.csv")
    fake["label"] = 0   # 0 = fake
    true["label"] = 1   # 1 = real

    df = pd.concat([fake, true], ignore_index=True)
    df["content"] = (df["title"] + " " + df["text"].apply(clean_text)).apply(clean_text)

    df = df[df["content"].str.len() > 0]
    df = df.drop_duplicates(subset="content")

    df[["content", "label"]].to_csv("data/clean.csv", index=False)
    print("Rows:", len(df))
    print(df["label"].value_counts())
    print(df["content"].iloc[-1][:300])