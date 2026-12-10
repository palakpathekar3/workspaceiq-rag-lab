import streamlit as st
import pandas as pd

from src.config import RESULTS_DIR
from src.document_loader import load_documents
from src.retriever import HybridRetriever
from src.retriever_v2 import ImprovedRetriever
from src.rag_pipeline import RAGPipeline
from src.rag_pipeline_v2 import ImprovedRAGPipeline


st.set_page_config(
    page_title="WorkspaceIQ",
    page_icon="🧠",
    layout="wide"
)


@st.cache_resource
def get_resources():

    documents = load_documents()

    v1 = HybridRetriever(documents)
    v2 = ImprovedRetriever(documents)

    return {
        "documents": documents,
        "retrievers": {
            "V1": v1,
            "V2": v2
        },
        "pipelines": {
            "V1": RAGPipeline(retriever=v1),
            "V2": ImprovedRAGPipeline(retriever=v2)
        }
    }


resources = get_resources()

st.sidebar.title("WorkspaceIQ")

st.sidebar.caption(
    "RAG Answer Quality Lab"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Policy Assistant",
        "Retrieval Explorer",
        "Evaluation Lab",
        "Knowledge Base"
    ]
)

version = st.sidebar.selectbox(
    "System version",
    ["V2", "V1"]
)

method = st.sidebar.selectbox(
    "Retrieval method",
    ["hybrid", "tfidf", "bm25"]
)

top_k = st.sidebar.slider(
    "Top K documents",
    1, 10, 5
)

st.sidebar.divider()

st.sidebar.info(
    "Synthetic workplace policies. "
    "Local Ollama inference."
)

st.title("WorkspaceIQ")

st.caption(
    "Workplace Policy Intelligence "
    "& RAG Answer Quality Lab"
)

a, b, c, d = st.columns(4)

a.metric("Documents", len(resources["documents"]))
b.metric("Benchmark Questions", 60)
c.metric("V2 Hit@5", "98%")
d.metric("Tests Passed", "45/45")

st.divider()


if page == "Policy Assistant":

    st.header("Policy Assistant")

    question = st.text_input(
        "Ask a workplace policy question",
        placeholder="How long are visitor passes valid?"
    )

    if st.button("Generate Answer", type="primary"):

        if not question.strip():
            st.warning("Enter a question.")

        else:

            try:

                with st.spinner("Retrieving and generating..."):

                    result = resources["pipelines"][
                        version
                    ].answer(
                        question,
                        top_k=top_k,
                        method=method
                    )

                st.subheader("Generated Answer")
                st.write(result.answer)

                x, y, z = st.columns(3)

                x.metric(
                    "Latency",
                    f"{result.latency_seconds:.3f}s"
                )

                y.metric(
                    "Citation ID Validity",
                    "Valid" if result.citation_valid
                    else "Invalid"
                )

                z.metric(
                    "Retrieved Documents",
                    len(result.retrieved_ids)
                )

                if result.abstained:
                    st.info("The system abstained.")

                st.caption(
                    "Citation ID validity does not "
                    "guarantee factual correctness."
                )

                st.subheader("Retrieved Evidence")

                for doc_id in result.retrieved_ids:

                    for doc in resources["documents"]:

                        if doc.doc_id == doc_id:

                            with st.expander(
                                f"{doc.doc_id} — {doc.title}"
                            ):
                                st.write(doc.content)

            except Exception as exc:
                st.error(str(exc))


elif page == "Retrieval Explorer":

    st.header("Retrieval Explorer")

    query = st.text_input(
        "Search query",
        placeholder="Guest badge validity"
    )

    if st.button("Compare Retrieval"):

        if not query.strip():
            st.warning("Enter a query.")

        else:

            for name in ["V1", "V2"]:

                st.subheader(name)

                results = resources["retrievers"][
                    name
                ].search(
                    query,
                    top_k=top_k,
                    method=method
                )

                rows = [
                    {
                        "Rank": r.rank,
                        "Document": r.document.doc_id,
                        "Title": r.document.title,
                        "Score": round(r.score, 4)
                    }
                    for r in results
                ]

                st.dataframe(
                    pd.DataFrame(rows),
                    width="stretch"
                )


elif page == "Evaluation Lab":

    st.header("Benchmark Evaluation")

    retrieval_path = (
        RESULTS_DIR
        / "comparison"
        / "retrieval_comparison.csv"
    )

    if retrieval_path.exists():

        retrieval = pd.read_csv(
            retrieval_path,
            index_col=0
        )

        st.subheader("Retrieval Performance")

        st.dataframe(retrieval)

        st.bar_chart(
            retrieval[
                ["hit_at_1", "hit_at_3", "hit_at_5"]
            ].T * 100,
            stack=False
        )

    paths = {
        "V1": RESULTS_DIR / "baseline" / "answer_summary.csv",
        "V2": RESULTS_DIR / "answer_summary_v2.csv"
    }

    rows = []

    for name, path in paths.items():

        if path.exists():

            summary = pd.read_csv(path)
            summary["version"] = name
            rows.append(summary)

    if rows:

        comparison = pd.concat(
            rows,
            ignore_index=True
        ).set_index("version")

        st.subheader("Answer Quality Comparison")

        st.dataframe(comparison.T)

        st.bar_chart(
            comparison[
                [
                    "correctness_pct",
                    "faithfulness_pct",
                    "abstention_accuracy_pct"
                ]
            ].T,
            stack=False
        )

    st.warning(
        "Evaluation labels are AI-assisted. "
        "V2 was tuned on the same benchmark, "
        "not an independent held-out test set."
    )


elif page == "Knowledge Base":

    st.header("Workplace Policy Documents")

    search = st.text_input("Filter documents")

    for doc in resources["documents"]:

        searchable = (
            doc.doc_id + " "
            + doc.title + " "
            + doc.content
        ).lower()

        if search.lower() in searchable:

            with st.expander(
                f"{doc.doc_id} — {doc.title}"
            ):
                st.write(doc.content)


st.divider()

st.caption(
    "WorkspaceIQ | RAG Answer Quality Lab "
    "| Developed by Palak Pathekar"
)
