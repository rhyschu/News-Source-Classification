import csv
from urllib.parse import unquote, urlparse

def url_to_text(url: str) -> str:
    """Turn a full URL or a leaderboard path into headline text."""
    path = urlparse(url.strip()).path.rstrip("/")
    title = unquote(path.split("/")[-1])
    if title.lower().endswith((".html", ".htm", ".shtml", ".php")):
        title = title.rsplit(".", 1)[0]
    words = title.replace("-", " ").replace("_", " ").split()
    headline_words = []
    for word in words:
        if not any(char.isdecimal() for char in word):
            headline_words.append(word)
    return " ".join(headline_words)

def url_to_label(url: str) -> str:
    """Read the source label from the hostname."""
    host = urlparse(url.strip()).hostname or ""
    if host == "foxnews.com" or host.endswith(".foxnews.com"):
        return "FoxNews"
    if host == "nbcnews.com" or host.endswith(".nbcnews.com"):
        return "NBC"
    return ""

def prepare_data(csv_path: str) -> tuple[list[str], list[str]]:
    """Read the URL column and return one headline per row."""
    texts = []
    labels = []
    with open(csv_path, encoding="utf-8", newline="") as csv_file:
        reader = csv.reader(csv_file)
        header = [column.strip().lower() for column in next(reader, [])]
        url_index = header.index("url")
        for row in reader:
            url = ""
            if url_index < len(row):
                url = row[url_index]
            texts.append(url_to_text(url))
            labels.append(url_to_label(url))
    if not any(labels):
        labels = []
    return texts, labels
