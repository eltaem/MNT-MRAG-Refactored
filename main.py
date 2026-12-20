"""
Demo interaktif Medical RAG untuk satu pasangan QA.

Alur:
    1. Pilih nomor QA (1 sampai jumlah QA pada dataset).
    2. Pilih model embedding.
    3. Pilih system prompt (P1, P2, P3).
    4. Pilih modalitas konteks.
    5. Retrieval, generasi, dan evaluasi dijalankan, lalu hasilnya
       ditampilkan di CLI dan disimpan sebagai file Markdown dan JSON.

Jalankan dari root proyek:
    python main.py
"""

from __future__ import annotations

import json
import logging
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import questionary

from qa_parser import QAEmbedding, QAItem, QAParser, QARecord
from src.configs import (
    STORAGE_CONFIG,
    DoublePassMergingChunkerConfig,
    EmbedderConfig,
    OllamaBackendConfig,
    OllamaTextGeneratorConfig,
    QARetrieverConfig,
    QdrantConfig,
    QdrantVectorStoreConfig,
    RAGEvaluatorConfig,
    RAGPipelineConfig,
    SingleDocumentRetrieverConfig,
)
from src.evaluator import RAGEvaluator
from src.models import OllamaTextGenerator
from src.nodes import MODALITY_NODE_TYPES
from src.rag_pipeline import RAGPipeline
from src.rag_schemas import (
    RAGEvaluationResult,
    RAGEvaluationSetup,
    RAGPipelineResult,
)
from src.utility import (
    Modality,
    clear_gpu,
    collect_pdfs,
    generate_document_id,
    logger,
)
from src.vector_store import SearchResult

# =====================================================
# Konfigurasi demo
# =====================================================

OUTPUT_DIR = Path("outputs") / "demo"
DOCUMENT_NAME_CACHE = OUTPUT_DIR / ".document_names.json"
LINE_WIDTH = 100

EMBEDDERS: dict[str, str] = {
    "Nemotron": "nvidia/llama-embed-nemotron-8b",
    "Octen": "Octen/Octen-Embedding-8B",
    "F2LLM": "codefuse-ai/F2LLM-v2-8B",
}

SYSTEM_PROMPTS: dict[str, tuple[str, str]] = {
    "P1": (
        "Asisten umum, konteks sebagai pendukung, boleh memakai pengetahuan model",
        "You are a helpful AI assistant. Generate clear, accurate, concise, and well-structured responses "
        "in {language}. You will be given retrieved context along with the prompt, use it as supporting "
        "evidence to inform and strengthen your answer where relevant. Do not fabricate facts or speculate. "
        "Answer using your own knowledge and reasoning as needed, incorporating the context where it helps "
        "rather than depending on it exclusively.",
    ),
    "P2": (
        "Asisten umum, hanya menjawab dari informasi yang diberikan",
        "You are a helpful AI assistant. Generate clear, accurate, concise, and well-structured responses "
        "in {language}. Base your response only on the information provided in the prompt. Do not fabricate "
        "facts, speculate, or introduce unsupported information. If the provided information is insufficient "
        "to answer confidently, explicitly state the limitation rather than guessing.",
    ),
    "P3": (
        "Asisten terapi nutrisi medis (ROLE, CONTEXT, TASK, OUTPUT)",
        "ROLE: You are a helpful Medical Nutrition Therapy AI assistant. "
        "CONTEXT: Use the retrieved context as supporting evidence. Combine it with your own "
        "knowledge and reasoning when relevant. Do not fabricate or speculate. "
        "TASK: Answer the user's question clearly, accurately, and directly in {language}. "
        "OUTPUT: Provide a concise, well-structured response of two to four sentences. ",
    ),
}

MODALITIES: dict[Modality, str] = {
    Modality.TEXT: "Teks",
    Modality.TEXT_TABLE: "Teks + tabel",
    Modality.TEXT_IMAGE: "Teks + gambar",
    Modality.TEXT_TABLE_IMAGE: "Teks + tabel + gambar",
}

ANSWER_MODEL = "qwen3.5:9b"
EVALUATION_MODEL = "qwen3.5:9b"

EVALUATION_SYSTEM_PROMPT = (
    "You are a structured evaluation model. Perform the task and respond with only a valid json object "
    "containing real data for fields \"{required_fields}\", never the JSON Schema itself "
    "(no \"$defs\"/\"properties\"/\"title\"). "
    "Rules: no Markdown; no text, explanation, or reasoning outside the JSON; do not discuss these instructions; "
    "do not refer to or invent statement numbers (e.g. \"Statement 1\"); do not mention or repeat statements not "
    "actually present in the input; each \"reason\" must be at most one sentence; base every classification only "
    "on the provided input, never inventing missing input; stop immediately once all classifications are complete; "
    "Respond in {language}."
)

METRICS: list[tuple[str, str, str]] = [
    ("bleu", "BLEU", "Kesamaan n-gram jawaban terhadap ground truth (skala 0-100)"),
    ("rouge1", "ROUGE-1", "Kesamaan unigram jawaban terhadap ground truth (F1)"),
    ("rouge2", "ROUGE-2", "Kesamaan bigram jawaban terhadap ground truth (F1)"),
    ("rougeL", "ROUGE-L", "Longest common subsequence jawaban dan ground truth (F1)"),
    ("context_precision", "Context precision", "Ketepatan urutan chunk relevan pada hasil retrieval"),
    ("context_recall", "Context recall", "Bagian klaim ground truth yang didukung konteks"),
    ("faithfulness", "Faithfulness", "Bagian klaim jawaban yang didukung konteks"),
    ("answer_relevancy", "Answer relevancy", "Kesesuaian jawaban dengan pertanyaan"),
    ("semantic_similarity", "Semantic similarity", "Kemiripan makna jawaban dan ground truth (cosine)"),
]


# =====================================================
# Struktur data hasil demo
# =====================================================

@dataclass
class RetrievalInspection:
    """Rincian retrieval satu dokumen: kandidat, dokumen terpilih, dan skor chunk."""

    candidate_k: int
    top_k: int
    node_types: list[str]
    candidates: list[SearchResult] = field(default_factory=list)
    document_counts: list[tuple[str, int]] = field(default_factory=list)
    selected_document_id: str | None = None
    final_hits: list[SearchResult] = field(default_factory=list)


@dataclass
class DemoRun:
    qa_number: int
    qa_total: int
    qa_item: QAItem
    qa_embedding_source: str
    embedder_key: str
    prompt_key: str
    modality: Modality
    setup: RAGEvaluationSetup
    pipeline_result: RAGPipelineResult
    evaluation: RAGEvaluationResult
    inspection: RetrievalInspection
    retrieval_consistent: bool
    user_prompt: str
    system_prompt: str
    document_names: dict[str, str]
    started_at: datetime
    total_time: float


# =====================================================
# Dataset dan konfigurasi
# =====================================================

def load_qa_items() -> list[QAItem]:
    if STORAGE_CONFIG.qa_json.exists():
        return QAParser.from_json(STORAGE_CONFIG.qa_json)

    if STORAGE_CONFIG.qa_raw_json.exists():
        return QAParser.from_raw_json(STORAGE_CONFIG.qa_raw_json)

    raise FileNotFoundError(
        f"Dataset QA tidak ditemukan di {STORAGE_CONFIG.qa_json} "
        f"maupun {STORAGE_CONFIG.qa_raw_json}. Jalankan qa_parser.py terlebih dahulu."
    )


def build_setup(
    embedder_key: str,
    prompt_key: str,
    modality: Modality,
) -> RAGEvaluationSetup:

    return RAGEvaluationSetup(
        embedder=EmbedderConfig(
            model_name=EMBEDDERS[embedder_key],
        ),
        chunker=DoublePassMergingChunkerConfig(),
        vector_store=QdrantVectorStoreConfig(
            backend=QdrantConfig(),
        ),
        rag=RAGPipelineConfig(),
        answer_generator=OllamaTextGeneratorConfig(
            model_name=ANSWER_MODEL,
            system_prompt=SYSTEM_PROMPTS[prompt_key][1],
            backend=OllamaBackendConfig(),
            num_predict=512,
        ),
        evaluation_generator=OllamaTextGeneratorConfig(
            model_name=EVALUATION_MODEL,
            system_prompt=EVALUATION_SYSTEM_PROMPT,
            backend=OllamaBackendConfig(),
            num_predict=4096,
            temperature=0.15,
            top_p=1,
            repeat_penalty=1.15,
        ),
        source_retriever=SingleDocumentRetrieverConfig(
            modality=modality,
        ),
        qa_retriever=QARetrieverConfig(),
    )


# =====================================================
# Pertanyaan interaktif (questionary)
# =====================================================

def _abort_if_none(value):
    if value is None:
        print("\nDemo dibatalkan.")
        sys.exit(0)
    return value


def ask_qa_number(total: int) -> int:

    def validate(text: str) -> bool | str:
        text = text.strip()

        if not text:
            return f"Nomor QA wajib diisi (1 sampai {total})."

        if not text.isdigit():
            return f"Input '{text}' bukan bilangan bulat. Masukkan angka 1 sampai {total}."

        number = int(text)

        if not 1 <= number <= total:
            return f"Nomor QA {number} di luar rentang. Masukkan angka 1 sampai {total}."

        return True

    answer = questionary.text(
        f"Nomor QA yang ingin diuji (1-{total}):",
        validate=validate,
    ).ask()

    return int(_abort_if_none(answer).strip())


def ask_embedder() -> str:
    answer = questionary.select(
        "Pilih model embedding:",
        choices=[
            questionary.Choice(title=f"{key}  ({model})", value=key)
            for key, model in EMBEDDERS.items()
        ],
    ).ask()

    return _abort_if_none(answer)


def ask_system_prompt() -> str:
    answer = questionary.select(
        "Pilih system prompt:",
        choices=[
            questionary.Choice(title=f"{key}  {desc}", value=key)
            for key, (desc, _) in SYSTEM_PROMPTS.items()
        ],
    ).ask()

    return _abort_if_none(answer)


def ask_modality() -> Modality:
    answer = questionary.select(
        "Pilih modalitas konteks:",
        choices=[
            questionary.Choice(title=label, value=modality.value)
            for modality, label in MODALITIES.items()
        ],
    ).ask()

    return Modality(_abort_if_none(answer))


# =====================================================
# Retrieval, generasi, evaluasi
# =====================================================

def get_qa_record(
    pipeline: RAGPipeline,
    qa_item: QAItem,
) -> tuple[QARecord, str]:
    """Ambil embedding pertanyaan dari koleksi QA; bila tidak ada, embed ulang."""

    records = pipeline.qa_retriever.scroll(
        limit=1,
        filters={"qa.qa_id": qa_item.qa_id},
    )

    if records:
        return records[0], "koleksi Qdrant (embedding tersimpan)"

    logger.warning(
        "QA '%s' tidak ditemukan di koleksi QA; pertanyaan di-embed ulang.",
        qa_item.qa_id,
    )

    question_embedding = pipeline.embedder.embed_documents([qa_item.question])[0]

    record = QARecord(
        qa=qa_item,
        embedding=QAEmbedding(
            qa_id=qa_item.qa_id,
            question_embedding=question_embedding,
            answer_embedding=[],
        ),
    )

    return record, "embedding ulang (tidak ditemukan di koleksi)"


def inspect_retrieval(
    pipeline: RAGPipeline,
    qa_record: QARecord,
    modality: Modality,
) -> RetrievalInspection:
    """Ulangi langkah SingleDocumentRetriever untuk mencatat skor dan kandidat dokumen."""

    retriever = pipeline.source_retriever
    store = retriever.vector_store
    collection = retriever.collection_name
    query = qa_record.embedding.question_embedding
    node_types = sorted(MODALITY_NODE_TYPES[modality])
    base_filter = {"chunk.node_type": node_types}

    inspection = RetrievalInspection(
        candidate_k=retriever.config.document_candidate_k,
        top_k=retriever.config.top_k,
        node_types=node_types,
    )

    inspection.candidates = store.search(
        collection_name=collection,
        query=query,
        top_k=inspection.candidate_k,
        filters=base_filter,
    )

    counts = Counter(
        hit.payload["chunk"]["document_id"]
        for hit in inspection.candidates
    )

    inspection.document_counts = counts.most_common()

    if not counts:
        return inspection

    inspection.selected_document_id = inspection.document_counts[0][0]

    inspection.final_hits = store.search(
        collection_name=collection,
        query=query,
        top_k=inspection.top_k,
        filters={
            **base_filter,
            "chunk.document_id": inspection.selected_document_id,
        },
    )

    return inspection


def load_document_names() -> dict[str, str]:
    """Petakan document_id (hash isi PDF) ke nama file PDF sumber, dengan cache."""

    cache: dict[str, dict] = {}

    if DOCUMENT_NAME_CACHE.exists():
        try:
            cache = json.loads(DOCUMENT_NAME_CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}

    try:
        pdfs = collect_pdfs(STORAGE_CONFIG.source_dir)
    except FileNotFoundError:
        return {
            entry["document_id"]: name
            for name, entry in cache.items()
        }

    updated: dict[str, dict] = {}

    for pdf in pdfs:
        stat = pdf.stat()
        entry = cache.get(pdf.name)

        if entry and entry.get("size") == stat.st_size and entry.get("mtime") == stat.st_mtime:
            updated[pdf.name] = entry
            continue

        try:
            updated[pdf.name] = {
                "document_id": generate_document_id(pdf),
                "size": stat.st_size,
                "mtime": stat.st_mtime,
            }
        except OSError:
            continue

    DOCUMENT_NAME_CACHE.parent.mkdir(parents=True, exist_ok=True)
    DOCUMENT_NAME_CACHE.write_text(json.dumps(updated, indent=2), encoding="utf-8")

    return {
        entry["document_id"]: name
        for name, entry in updated.items()
    }


def run_demo(
    qa_number: int,
    qa_total: int,
    qa_item: QAItem,
    embedder_key: str,
    prompt_key: str,
    modality: Modality,
) -> DemoRun:

    started_at = datetime.now()
    start = time.perf_counter()
    setup = build_setup(embedder_key, prompt_key, modality)

    print_step(1, 4, "Menyiapkan pipeline dan mengambil embedding pertanyaan")
    pipeline = RAGPipeline.build(setup)
    qa_record, qa_source = get_qa_record(pipeline, qa_item)

    print_step(2, 4, "Retrieval dan generasi jawaban")
    pipeline_result = pipeline.generate_sample(qa_record)
    inspection = inspect_retrieval(pipeline, qa_record, modality)

    consistent = [
        hit.payload["chunk"]["text"] for hit in inspection.final_hits
    ] == pipeline_result.sample.retrieved_chunks

    user_prompt = pipeline._build_prompt(
        question=pipeline_result.sample.question,
        chunks=pipeline_result.sample.retrieved_chunks,
    )
    system_prompt = setup.answer_generator.system_prompt.format(
        language=setup.answer_generator.language,
    )

    print_step(3, 4, "Evaluasi metrik (RAGAS, BLEU, ROUGE)")
    evaluation_generator = OllamaTextGenerator(setup.evaluation_generator)
    evaluation_generator.load_pretrained()

    try:
        evaluator = RAGEvaluator(
            config=RAGEvaluatorConfig(),
            embedder=pipeline.embedder,
            generator=evaluation_generator,
        )
        evaluation = evaluator.evaluate(pipeline_result)
    finally:
        clear_gpu()

    print_step(4, 4, "Mencocokkan document_id dengan nama file sumber")
    document_names = load_document_names()

    return DemoRun(
        qa_number=qa_number,
        qa_total=qa_total,
        qa_item=qa_item,
        qa_embedding_source=qa_source,
        embedder_key=embedder_key,
        prompt_key=prompt_key,
        modality=modality,
        setup=setup,
        pipeline_result=pipeline_result,
        evaluation=evaluation,
        inspection=inspection,
        retrieval_consistent=consistent,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        document_names=document_names,
        started_at=started_at,
        total_time=time.perf_counter() - start,
    )


# =====================================================
# Utilitas tampilan
# =====================================================

def split_question(question: str) -> tuple[str, str, str]:
    """Pertanyaan dataset berformat 'antropometri | diagnosis | pertanyaan'."""

    parts = [part.strip() for part in question.split(" | ")]

    if len(parts) >= 3:
        return parts[0], parts[1], " | ".join(parts[2:])

    return "", "", question.strip()


def doc_name(run: DemoRun, document_id: str | None) -> str:
    if document_id is None:
        return "-"
    return run.document_names.get(document_id, f"(nama tidak ditemukan) {document_id}")


def chunk_field(hit: SearchResult, key: str, default="-"):
    chunk = hit.payload.get("chunk", {})
    if key in ("page_number", "chunk_index"):
        return chunk.get("metadata", {}).get(key, default)
    return chunk.get(key, default)


def fmt_metric(key: str, value: float) -> str:
    return f"{value:.2f}" if key == "bleu" else f"{value:.4f}"


def wrap(text: str, indent: str = "  ") -> str:
    return textwrap.fill(
        " ".join(text.split()),
        width=LINE_WIDTH,
        initial_indent=indent,
        subsequent_indent=indent,
    )


def md_cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def md_quote(text: str) -> str:
    return "\n".join(f"> {line}" if line.strip() else ">" for line in text.strip().splitlines())


# =====================================================
# Output CLI
# =====================================================

def rule(title: str) -> None:
    print()
    print("=" * LINE_WIDTH)
    print(title)
    print("=" * LINE_WIDTH)


def print_step(index: int, total: int, text: str) -> None:
    print(f"[{index}/{total}] {text} ...", flush=True)


def print_kv(rows: list[tuple[str, str]]) -> None:
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print(f"  {key:<{width}} : {value}")


def print_report(run: DemoRun) -> None:
    sample = run.evaluation.sample
    metrics = run.evaluation.metrics
    runtime = run.evaluation.runtime
    inspection = run.inspection
    anthropometric, diagnosis, question = split_question(sample.question)

    rule("KONFIGURASI")
    print_kv([
        ("QA", f"{run.qa_number} dari {run.qa_total}  (qa_id {sample.qa_id})"),
        ("Model embedding", f"{run.embedder_key} ({run.setup.embedder.model_name})"),
        ("System prompt", f"{run.prompt_key} - {SYSTEM_PROMPTS[run.prompt_key][0]}"),
        ("Modalitas", f"{MODALITIES[run.modality]} (node: {', '.join(inspection.node_types)})"),
        ("Generator jawaban", run.setup.answer_generator.model_name),
        ("Generator evaluasi", run.setup.evaluation_generator.model_name),
        ("Koleksi sumber", run.setup.source_collection),
        ("Embedding pertanyaan", run.qa_embedding_source),
    ])

    rule("PERTANYAAN")
    if anthropometric:
        print("  Antropometri:")
        print(wrap(anthropometric, "    "))
        print("  Diagnosis medis:")
        print(wrap(diagnosis, "    "))
        print("  Pertanyaan:")
        print(wrap(question, "    "))
    else:
        print(wrap(question))

    rule("RETRIEVAL")
    print(f"  Kandidat dokumen (top-{inspection.candidate_k} chunk, sebelum memilih dokumen):")
    for document_id, count in inspection.document_counts:
        mark = "  <- terpilih" if document_id == inspection.selected_document_id else ""
        print(f"    {count:>2} chunk  {doc_name(run, document_id)}{mark}")

    print()
    print(f"  Dokumen sumber terpilih : {doc_name(run, inspection.selected_document_id)}")
    print(f"  document_id             : {inspection.selected_document_id or '-'}")
    print(f"  Waktu retrieval         : {runtime.retrieval_time:.4f} s")

    if not run.retrieval_consistent:
        print("  Peringatan: hasil pemeriksaan skor berbeda dari chunk yang dipakai pipeline.")

    hits = inspection.final_hits if run.retrieval_consistent else []

    for index, text in enumerate(sample.retrieved_chunks, start=1):
        hit = hits[index - 1] if index <= len(hits) else None
        print()
        if hit is not None:
            print(
                f"  Chunk {index}  skor {hit.score:.4f}  |  jenis {chunk_field(hit, 'node_type')}  |  "
                f"halaman {chunk_field(hit, 'page_number')}  |  indeks {chunk_field(hit, 'chunk_index')}"
            )
        else:
            print(f"  Chunk {index}")
        print(wrap(text, "    "))

    rule("JAWABAN MODEL")
    print(wrap(sample.generated_answer))

    rule("GROUND TRUTH")
    print(wrap(sample.ground_truth))

    rule("METRIK EVALUASI")
    for key, label, _ in METRICS:
        print(f"  {label:<20} {fmt_metric(key, getattr(metrics, key)):>10}")

    rule("WAKTU PROSES")
    print_kv([
        ("Retrieval", f"{runtime.retrieval_time:.4f} s"),
        ("Generasi", f"{runtime.generation_time:.4f} s"),
        ("Evaluasi metrik", f"{runtime.metric_evaluation_time:.4f} s"),
        ("Total pipeline", f"{runtime.total_time:.4f} s"),
        ("Total demo", f"{run.total_time:.4f} s (termasuk memuat model)"),
    ])


# =====================================================
# Output Markdown
# =====================================================

def build_markdown(run: DemoRun) -> str:
    sample = run.evaluation.sample
    metrics = run.evaluation.metrics
    runtime = run.evaluation.runtime
    inspection = run.inspection
    setup = run.setup
    answer_cfg = setup.answer_generator
    eval_cfg = setup.evaluation_generator
    anthropometric, diagnosis, question = split_question(sample.question)

    L: list[str] = []

    L.append(f"# Demo Medical RAG: QA {run.qa_number} dari {run.qa_total}\n")
    L.append(f"Dijalankan pada {run.started_at.strftime('%d-%m-%Y %H:%M:%S')}.\n")

    L.append("## Daftar isi\n")
    for i, title in enumerate([
        "Konfigurasi", "Pertanyaan", "Retrieval", "Prompt ke generator",
        "Jawaban model", "Ground truth", "Metrik evaluasi", "Waktu proses",
    ], start=1):
        L.append(f"{i}. {title}")
    L.append("")

    # 1. Konfigurasi
    L.append("## 1. Konfigurasi\n")
    L.append("| Komponen | Nilai |")
    L.append("|:---|:---|")
    rows = [
        ("Nomor QA", f"{run.qa_number} dari {run.qa_total}"),
        ("qa_id", f"`{sample.qa_id}`"),
        ("Model embedding", f"{run.embedder_key} (`{setup.embedder.model_name}`)"),
        ("Dimensi embedding", setup.embedder.target_dimension),
        ("System prompt", f"{run.prompt_key}: {SYSTEM_PROMPTS[run.prompt_key][0]}"),
        ("Modalitas", f"{MODALITIES[run.modality]} (`{run.modality.value}`)"),
        ("Jenis node yang diizinkan", ", ".join(inspection.node_types)),
        ("Chunker", f"`{setup.chunker.name}` (chunk_size {setup.chunker.chunk_size})"),
        ("Retriever", f"{setup.source_retriever.name}, kandidat {inspection.candidate_k}, top-k {inspection.top_k}"),
        ("Koleksi sumber", f"`{setup.source_collection}`"),
        ("Koleksi QA", f"`{setup.qa_collection}`"),
        ("Sumber embedding pertanyaan", run.qa_embedding_source),
        ("Generator jawaban", f"`{answer_cfg.model_name}` (temperature {answer_cfg.temperature}, top_p {answer_cfg.top_p}, "
                              f"repeat_penalty {answer_cfg.repeat_penalty}, num_predict {answer_cfg.num_predict})"),
        ("Generator evaluasi", f"`{eval_cfg.model_name}` (temperature {eval_cfg.temperature}, top_p {eval_cfg.top_p}, "
                               f"repeat_penalty {eval_cfg.repeat_penalty}, num_predict {eval_cfg.num_predict})"),
        ("Bahasa keluaran", answer_cfg.language),
    ]
    for key, value in rows:
        L.append(f"| {key} | {md_cell(value)} |")
    L.append("")

    # 2. Pertanyaan
    L.append("## 2. Pertanyaan\n")
    if anthropometric:
        L.append("**Antropometri**\n")
        L.append(md_quote(anthropometric) + "\n")
        L.append("**Diagnosis medis**\n")
        L.append(md_quote(diagnosis) + "\n")
        L.append("**Pertanyaan**\n")
        L.append(md_quote(question) + "\n")
    else:
        L.append(md_quote(question) + "\n")

    # 3. Retrieval
    L.append("## 3. Retrieval\n")
    L.append(
        f"Retriever mengambil {inspection.candidate_k} chunk teratas dari seluruh dokumen "
        f"(jenis node: {', '.join(inspection.node_types)}), memilih dokumen yang paling sering muncul, "
        f"lalu mengambil {inspection.top_k} chunk teratas dari dokumen tersebut.\n"
    )

    L.append("### 3.1 Dokumen sumber terpilih\n")
    L.append("| Keterangan | Nilai |")
    L.append("|:---|:---|")
    L.append(f"| Nama dokumen | {md_cell(doc_name(run, inspection.selected_document_id))} |")
    L.append(f"| document_id | `{inspection.selected_document_id or '-'}` |")
    selected_count = dict(inspection.document_counts).get(inspection.selected_document_id, 0)
    L.append(f"| Jumlah chunk di antara kandidat | {selected_count} dari {len(inspection.candidates)} |")
    L.append(f"| Waktu retrieval | {runtime.retrieval_time:.4f} s |")
    L.append("")

    L.append("### 3.2 Sebaran dokumen pada kandidat\n")
    L.append("| Dokumen | Jumlah chunk | Terpilih |")
    L.append("|:---|:---:|:---:|")
    for document_id, count in inspection.document_counts:
        chosen = "Ya" if document_id == inspection.selected_document_id else ""
        L.append(f"| {md_cell(doc_name(run, document_id))} | {count} | {chosen} |")
    L.append("")

    L.append(f"### 3.3 Kandidat chunk (top-{inspection.candidate_k})\n")
    L.append("| Peringkat | Skor cosine | Dokumen | Halaman | Jenis | Cuplikan |")
    L.append("|:---:|:---:|:---|:---:|:---:|:---|")
    for rank, hit in enumerate(inspection.candidates, start=1):
        snippet = " ".join(str(chunk_field(hit, "text", "")).split())[:120]
        L.append(
            f"| {rank} | {hit.score:.4f} | {md_cell(doc_name(run, chunk_field(hit, 'document_id', None)))} | "
            f"{chunk_field(hit, 'page_number')} | {chunk_field(hit, 'node_type')} | {md_cell(snippet)}... |"
        )
    L.append("")

    L.append(f"### 3.4 Chunk yang dipakai sebagai konteks ({len(sample.retrieved_chunks)} chunk)\n")
    if not run.retrieval_consistent:
        L.append("Catatan: pemeriksaan skor menghasilkan urutan chunk berbeda dari pipeline, "
                 "sehingga skor tidak ditampilkan.\n")
    hits = inspection.final_hits if run.retrieval_consistent else []
    for index, text in enumerate(sample.retrieved_chunks, start=1):
        L.append(f"#### Chunk {index}\n")
        hit = hits[index - 1] if index <= len(hits) else None
        if hit is not None:
            L.append("| Skor cosine | Jenis node | Halaman | Indeks chunk | chunk_id |")
            L.append("|:---:|:---:|:---:|:---:|:---|")
            L.append(
                f"| {hit.score:.4f} | {chunk_field(hit, 'node_type')} | {chunk_field(hit, 'page_number')} | "
                f"{chunk_field(hit, 'chunk_index')} | `{hit.id}` |"
            )
            L.append("")
        L.append(md_quote(text) + "\n")

    # 4. Prompt
    L.append("## 4. Prompt ke generator\n")
    L.append("**System prompt**\n")
    L.append("```text")
    L.append(textwrap.fill(run.system_prompt, width=LINE_WIDTH))
    L.append("```\n")
    L.append("**User prompt (konteks + pertanyaan)**\n")
    L.append("```text")
    L.append(run.user_prompt)
    L.append("```\n")

    # 5-6. Jawaban
    L.append("## 5. Jawaban model\n")
    L.append(md_quote(sample.generated_answer) + "\n")
    L.append(f"Panjang jawaban: {len(sample.generated_answer.split())} kata. "
             f"Waktu generasi: {runtime.generation_time:.4f} s.\n")

    L.append("## 6. Ground truth\n")
    L.append(md_quote(sample.ground_truth) + "\n")
    L.append(f"Panjang ground truth: {len(sample.ground_truth.split())} kata.\n")

    # 7. Metrik
    L.append("## 7. Metrik evaluasi\n")
    L.append("| Kelompok | Metrik | Nilai | Keterangan |")
    L.append("|:---|:---|:---:|:---|")
    for key, label, desc in METRICS:
        group = "Leksikal" if key in ("bleu", "rouge1", "rouge2", "rougeL") else "RAGAS"
        L.append(f"| {group} | {label} | {fmt_metric(key, getattr(metrics, key))} | {desc} |")
    L.append("")
    L.append("BLEU berskala 0 sampai 100; metrik lain berskala 0 sampai 1. Seluruh metrik: makin tinggi makin baik.\n")

    # 8. Waktu
    L.append("## 8. Waktu proses\n")
    L.append("| Tahap | Waktu (s) |")
    L.append("|:---|---:|")
    L.append(f"| Retrieval | {runtime.retrieval_time:.4f} |")
    L.append(f"| Generasi jawaban | {runtime.generation_time:.4f} |")
    L.append(f"| Evaluasi metrik | {runtime.metric_evaluation_time:.4f} |")
    L.append(f"| Total pipeline | {runtime.total_time:.4f} |")
    L.append(f"| Total demo (termasuk memuat model) | {run.total_time:.4f} |")
    L.append("")

    return "\n".join(L)


def save_outputs(run: DemoRun) -> tuple[Path, Path]:
    stamp = run.started_at.strftime("%Y%m%d_%H%M%S")
    stem = f"demo_qa{run.qa_number:03d}_{run.embedder_key}_{run.prompt_key}_{run.modality.value}_{stamp}"

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    md_path = OUTPUT_DIR / f"{stem}.md"
    md_path.write_text(build_markdown(run), encoding="utf-8")

    json_path = OUTPUT_DIR / f"{stem}.json"
    run.evaluation.to_json(json_path)

    return md_path, json_path


# =====================================================
# Main
# =====================================================

def main() -> None:
    logger.setLevel(logging.WARNING)

    print("Demo Medical RAG untuk rekomendasi terapi nutrisi medis anak")
    print("-" * LINE_WIDTH)

    qa_items = load_qa_items()
    total = len(qa_items)

    qa_number = ask_qa_number(total)
    qa_item = qa_items[qa_number - 1]

    _, _, preview = split_question(qa_item.question)
    print(wrap(f"Pertanyaan QA {qa_number}: {preview}", ""))
    print()

    embedder_key = ask_embedder()
    prompt_key = ask_system_prompt()
    modality = ask_modality()

    print()
    print(
        f"Menjalankan QA {qa_number} | {embedder_key} | {prompt_key} | {MODALITIES[modality]}"
    )

    try:
        run = run_demo(
            qa_number=qa_number,
            qa_total=total,
            qa_item=qa_item,
            embedder_key=embedder_key,
            prompt_key=prompt_key,
            modality=modality,
        )

        print_report(run)

        md_path, json_path = save_outputs(run)
    finally:
        DOCUMENT_NAME_CACHE.unlink(missing_ok=True)

    rule("FILE KELUARAN")
    print(f"  Laporan Markdown : {md_path}")
    print(f"  Detail JSON      : {json_path}")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDemo dihentikan.")
        sys.exit(130)