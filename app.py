"""Streamlit client for the API."""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Legal Chatbot", layout="wide")
st.title("Legal Document Assistant")
st.info("This tool provides legal information only. It is not legal advice.")

if "chat" not in st.session_state or st.sidebar.button("🗑️ Clear Chat"):
    st.session_state.chat = []


def show(msg):
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Sources"):
                for i, s in enumerate(msg["sources"], 1):
                    st.markdown(f"**[{i}] {s['source']}**: {s['section']}")
                    st.text(s["text"])


for msg in st.session_state.chat:
    show(msg)

if question := st.chat_input("Ask a legal question", max_chars=2000):
    show({"role": "user", "content": question})
    history = [{"role": m["role"], "content": m["content"][:8000]}
               for m in st.session_state.chat[-6:]]
    try:
        with st.spinner("Analyzing legal documents..."):
            res = requests.post(f"{API_URL}/chat", json={"question": question, "history": history},
                                headers={"X-API-Key": os.getenv("API_KEY", "")}, timeout=90)
            res.raise_for_status()
            data = res.json()
    except requests.RequestException as e:
        st.error(f"Could not reach the assistant: {e}")
    else:
        reply = {"role": "assistant", "content": data["answer"], "sources": data["sources"]}
        show(reply)
        st.session_state.chat += [{"role": "user", "content": question}, reply]