from ingest import ingest_pdf
import os

def test_ingest_pdf_returns_chunk_count():
    sample_pdf_path = os.path.join("tests", "sample.pdf")

    chunk_count = ingest_pdf(sample_pdf_path)

    assert isinstance(chunk_count, int)
    assert chunk_count >= 0
