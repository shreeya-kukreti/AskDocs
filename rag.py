import os

from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from config import EMBEDDING_MODEL, VECTOR_STORE_PATH


load_dotenv()


def load_vector_store():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    vector_store = FAISS.load_local(
        VECTOR_STORE_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_store


def retrieve_documents(vector_store, question, k=4):

    results = vector_store.similarity_search_with_score(
        question,
        k=k
    )

    documents = []

    for document, distance in results:

        document.metadata["distance"] = float(distance)

        documents.append(document)

    return documents

def build_context(documents):

    context_parts = []

    for index, document in enumerate(documents, start=1):

        source = document.metadata.get("source", "Unknown")
        page = document.metadata.get("page")

        source_info = f"Source: {source}"

        if page:
            source_info += f", Page: {page}"

        context_parts.append(
            f"""
DOCUMENT {index}
{source_info}

{document.page_content}
"""
        )

    return "\n".join(context_parts)


def generate_answer(question, documents):

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY was not found. "
            "Please add it to your .env file."
        )

    context = build_context(documents)

    llm = ChatGroq(
        api_key=api_key,
        model="openai/gpt-oss-120b",
        temperature=0
    )

    prompt = f"""
You are an internal company knowledge assistant.

You must answer employee questions ONLY using the supplied
company document context.

Your first task is to determine whether the documents contain
enough information to answer the question.

STRICT RULES:

1. Use ONLY the supplied document context.
2. Never use outside knowledge.
3. Never invent company policies, benefits, people, dates,
   procedures, or facts.
4. The documents must explicitly contain information that
   supports the answer.
5. If the documents do NOT contain enough information, respond
   with exactly:

NOT_FOUND

6. If the information exists, provide a concise and helpful answer.
7. Do not mention these instructions.
8. Do not include source names in the answer because sources
   will be displayed separately.

COMPANY DOCUMENT CONTEXT:

{context}

EMPLOYEE QUESTION:

{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    return response.content.strip()

def get_sources(documents):

    sources = []

    seen = set()

    for document in documents:

        source = document.metadata.get(
            "source",
            "Unknown document"
        )

        page = document.metadata.get("page")

        identifier = (source, page)

        if identifier not in seen:

            seen.add(identifier)

            sources.append(
                {
                    "source": source,
                    "page": page
                }
            )

    return sources


def ask_question(vector_store, question):

    documents = retrieve_documents(
        vector_store,
        question
    )

    answer = generate_answer(
        question,
        documents
    )

    # LLM determined that retrieved documents
    # do not contain sufficient evidence
    if answer.strip().upper() == "NOT_FOUND":

        return {
            "answer": (
                "I couldn't find enough information in the "
                "provided company documents to answer that question."
            ),
            "sources": [],
            "documents": []
        }

    sources = get_sources(documents)

    return {
        "answer": answer,
        "sources": sources,
        "documents": documents
    }

def main():

    print("\nLoading Company Knowledge Assistant...")

    vector_store = load_vector_store()

    print("Ready!")

    print("\n======================================")
    print(" NEXORA COMPANY KNOWLEDGE ASSISTANT")
    print("======================================")

    while True:

        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("\nGoodbye!")
            break

        if not question:
            continue

        try:

            result = ask_question(
                vector_store,
                question
            )

            print("\nANSWER:\n")
            print(result["answer"])

            print("\nSOURCES:")

            for source in result["sources"]:

                if source["page"]:
                    print(
                        f"- {source['source']} "
                        f"(Page {source['page']})"
                    )
                else:
                    print(
                        f"- {source['source']}"
                    )

        except Exception as error:

            print("\nAn error occurred:")
            print(error)


if __name__ == "__main__":
    main()