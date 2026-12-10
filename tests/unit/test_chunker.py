from culsans_research.ingestion.chunker import chunk_prose, chunk_table
from culsans_research.ingestion.segmenter import segment_text

SENT = "La muestra incluyo pacientes de tres hospitales con seguimiento a doce meses. "


def test_short_prose_is_one_chunk():
    assert chunk_prose("Una frase corta.") == ["Una frase corta."]


def test_prose_chunks_respect_size_overlap_and_sentence_boundaries():
    text = " ".join(f"Frase numero {i} sobre el seguimiento de pacientes en tres hospitales." for i in range(60))
    chunks = chunk_prose(text)
    assert len(chunks) > 3 and all(len(c) <= 1200 for c in chunks)
    assert all(c.endswith(".") for c in chunks)  # corta en limite de oracion
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert a.split(". ")[-1] in b  # solape: la ultima oracion del bloque previo reaparece
    assert len(set(chunks)) == len(chunks)


def test_giant_sentence_is_hard_split():
    chunks = chunk_prose("x" * 3000)
    assert all(len(c) <= 1200 for c in chunks) and sum(len(c) for c in chunks) >= 3000


def test_table_kept_whole_up_to_4000_chars():
    table = "\n".join(f"| fila {i} | {i * 3} |" for i in range(100))
    assert len(table) < 4000 and chunk_table(table) == [table]
    big = "\n".join(f"| fila {i} | {i * 3} |" + "x" * 50 for i in range(200))
    parts = chunk_table(big)
    assert len(parts) > 1 and all(len(p) <= 4000 for p in parts)


def test_segmenter_applies_chunking():
    doc = "# Metodos\n\n" + (SENT * 40) + "\n\n| a | b |\n| 1 | 2 |\n"
    segs = segment_text("d", doc)
    prose = [s for s in segs if s.content_type == "prose"]
    assert len(prose) > 1 and all(len(s.text) <= 1200 for s in prose)
    assert [s.content_type for s in segs].count("table") == 1
