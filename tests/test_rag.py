import os
import shutil
import pytest
from rag import answer_question, VECTOR_DIR

def test_answer_question_without_vector_store():
    if os.path.exists(VECTOR_DIR):
        shutil.rmtree(VECTOR_DIR)

    response, sources = answer_question("What is this document about?")
    assert response == "Upload a PDF first."
    assert sources == []
