from datetime import datetime

from rag.pipeline import get_rag_chain


class RAGUnavailableError(Exception):
    """Index/vectorstore tidak bisa disiapkan."""


class UpstreamError(Exception):
    """LLM upstream gagal atau mengembalikan jawaban kosong."""


def answer(query):
    try:
        chain = get_rag_chain()
    except Exception as e:
        raise RAGUnavailableError("gagal menyiapkan chain") from e
    for _ in range(2):
        try:
            result = chain.invoke(query)
        except Exception as e:
            raise UpstreamError("panggilan ke model gagal") from e
        if isinstance(result, str) and result.strip():
            return result
    raise UpstreamError("jawaban kosong dari model")


def request_chatbot(query):
    user_record = {
        "sender": "user",
        "message": query,
        "timestamp": datetime.now().isoformat(),
    }
    answer_text = answer(query)
    chatbot_record = {
        "sender": "chatbot",
        "message": answer_text,
        "timestamp": datetime.now().isoformat(),
    }
    return {"user": user_record, "chatbot": chatbot_record}
