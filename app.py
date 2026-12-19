import streamlit as st
from answer import retrieve, build_prompt, ask_llm

st.title("⚖️ Assistant Code du travail marocain")
st.caption("Réponses basées uniquement sur le Code du travail. Ce n'est pas un avis juridique.")

question = st.chat_input("Pose ta question...")

if question:
    st.chat_message("user").write(question)

    with st.spinner("Recherche dans le Code du travail..."):
        passages = retrieve(question)
        answer = ask_llm(build_prompt(question, passages))

    with st.chat_message("assistant"):
        st.write(answer)
        with st.expander("📚 Articles consultés"):
            for text, meta in passages:
                st.markdown(f"**Article {meta['article']}** (page {meta['page']})")
                st.caption(text[:300] + "...")