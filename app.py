import re
import io
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict

import numpy as np
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass
class Node:
    node_id: int
    title: str
    canon_text: str


def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def extract_text_from_pdf(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    parts = []
    for page in reader.pages:
        parts.append(page.extract_text() or "")
    return normalize_text("\n\n".join(parts))


def split_into_nodes(raw_text: str, max_chars: int = 1200) -> List[Node]:
    text = normalize_text(raw_text)
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    nodes = []
    buf = []
    buf_len = 0
    node_id = 1
    for p in paragraphs:
        if buf and buf_len + len(p) > max_chars:
            nodes.append(Node(node_id, f"Scene {node_id}", "\n\n".join(buf)))
            node_id += 1
            buf = []
            buf_len = 0
        buf.append(p)
        buf_len += len(p)
    if buf:
        nodes.append(Node(node_id, f"Scene {node_id}", "\n\n".join(buf)))
    return nodes


def extract_dialogues(text: str) -> List[str]:
    lines = text.split("\n")
    result = []
    for l in lines:
        l = l.strip()
        if not l:
            continue
        if l.startswith("—") or ":" in l:
            result.append(l)
    return result[:40]


def extract_characters(text: str) -> List[str]:
    words = re.findall(r"[А-ЯЁ][а-яё]{2,}", text)
    freq = {}
    for w in words:
        freq[w] = freq.get(w, 0) + 1
    items = sorted(freq.items(), key=lambda x: -x[1])
    return [w for w, _ in items[:10]]


def summarize(text: str, max_sents: int = 3) -> List[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) <= max_sents:
        return sentences
    vec = TfidfVectorizer()
    X = vec.fit_transform(sentences)
    scores = np.asarray(X.sum(axis=1)).ravel()
    idx = np.argsort(-scores)[:max_sents]
    return [sentences[i] for i in sorted(idx)]


def structure_scene(text: str) -> Dict:
    return {
        "summary": summarize(text),
        "characters": extract_characters(text),
        "dialogues": extract_dialogues(text)
    }


def structured_to_txt(nodes, structured):
    out = []
    for n in nodes:
        s = structured.get(n.node_id, {})
        out.append(f"=== {n.title} ===")
        out.append("РЕЗЮМЕ:")
        for x in s.get("summary", []):
            out.append("- " + x)
        out.append("ПЕРСОНАЖИ:")
        out.append(", ".join(s.get("characters", [])))
        out.append("ДИАЛОГИ:")
        for x in s.get("dialogues", []):
            out.append(x)
        out.append("")
    return "\n".join(out)


st.set_page_config(page_title="VN Offline Structurer", layout="wide")
st.title("VN Offline Structurer")

if "nodes" not in st.session_state:
    st.session_state.nodes = []
if "structured" not in st.session_state:
    st.session_state.structured = {}

max_chars = st.slider("Макс длина сцены", 400, 2500, 1200)

mode = st.radio("Источник", ["PDF", "TXT", "Вставить текст"])

raw_text = ""

if mode == "PDF":
    pdf = st.file_uploader("PDF", type=["pdf"])
    if pdf:
        raw_text = extract_text_from_pdf(pdf.read())

elif mode == "TXT":
    txt = st.file_uploader("TXT", type=["txt"])
    if txt:
        raw_text = normalize_text(txt.read().decode("utf-8", errors="ignore"))

else:
    raw_text = st.text_area("Текст", height=200)

if st.button("Создать сцены"):
    if raw_text:
        st.session_state.nodes = split_into_nodes(raw_text, max_chars)
        st.success(f"Сцен: {len(st.session_state.nodes)}")

if st.session_state.nodes:
    titles = [n.title for n in st.session_state.nodes]
    idx = st.selectbox("Сцена", range(len(titles)), format_func=lambda i: titles[i])
    st.text_area("Текст сцены", value=st.session_state.nodes[idx].canon_text, height=200)

if st.button("Сделать структуру"):
    structured = {}
    for n in st.session_state.nodes:
        structured[n.node_id] = structure_scene(n.canon_text)
    st.session_state.structured = structured
    st.success("Готово")

if st.session_state.structured:
    st.download_button(
        "Скачать структуру TXT",
        data=structured_to_txt(st.session_state.nodes, st.session_state.structured),
        file_name="structured.txt"
    )