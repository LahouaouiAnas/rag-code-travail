import streamlit as st
from rag.pipeline import retrieve, build_prompt, ask_llm

st.title("⚖️ Assistant Code du travail marocain")
st.caption("Réponses basées uniquement sur le Code du travail. Ce n'est pas un avis juridique.")

# 1. Créer la mémoire la première fois
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(passages):
    with st.expander("📚 Articles consultés"):
        for text, meta in passages:
            page = f", page {meta['page']}" if meta["page"] else ""
            st.markdown(f"**{meta['source']}** – {meta['title'] or 'sans titre'}{page}")
            st.caption(text[:300] + "...")


# 2. Réafficher tout l'historique
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("passages"):
            show_sources(msg["passages"])

# 3. Nouvelle question
question = st.chat_input("Pose ta question...")

if question:
    st.chat_message("user").write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Recherche dans le Code du travail..."):
        passages = retrieve(question)
        answer = ask_llm(build_prompt(question, passages))

    with st.chat_message("assistant"):
        st.write(answer)
        show_sources(passages)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "passages": passages}
    )