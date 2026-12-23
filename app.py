import streamlit as st

from rag import config, pipeline
from rag.indexer import index_file
from rag.loaders import LOADERS

st.title("⚖️ Assistant documents juridiques et administratifs")
st.caption("Réponses basées uniquement sur les documents indexés. Ce n'est pas un avis juridique.")

# --- Sidebar: upload a document --------------------------------------------
with st.sidebar:
    st.header("📄 Ajouter un document")
    uploaded = st.file_uploader(
        "PDF, Word, TXT ou Markdown",
        type=[ext.lstrip(".") for ext in LOADERS],
    )
    if uploaded is not None and st.button("Indexer ce document"):
        path = config.DATA_DIR / uploaded.name
        path.write_bytes(uploaded.getbuffer())  # save it in data/
        with st.spinner(f"Indexation de {uploaded.name}..."):
            count = index_file(path, pipeline.collection, pipeline.model)
            pipeline.refresh_search_index()
        if count:
            st.success(f"{uploaded.name} : {count} morceaux indexés. Tu peux poser tes questions !")
        else:
            st.warning(f"{uploaded.name} : aucun texte trouvé (document scanné ?).")

    st.header("📚 Documents indexés")
    for name in sorted({m["source"] for m in pipeline.METAS}):
        st.write("•", name)

# --- Chat --------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(passages):
    with st.expander("📚 Sources consultées"):
        for text, meta in passages:
            page = f", page {meta['page']}" if meta["page"] else ""
            st.markdown(f"**{meta['source']}** – {meta['title'] or 'sans titre'}{page}")
            st.caption(text[:300] + "...")


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("passages"):
            show_sources(msg["passages"])

question = st.chat_input("Pose ta question...")

if question:
    st.chat_message("user").write(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.spinner("Recherche dans les documents..."):
        passages = pipeline.retrieve(question)
        answer = pipeline.ask_llm(pipeline.build_prompt(question, passages))

    with st.chat_message("assistant"):
        st.write(answer)
        show_sources(passages)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "passages": passages}
    )