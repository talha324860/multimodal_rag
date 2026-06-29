"""
rag_pro.ipynb'yi temizle, eksikleri ekle, github-ready hale getir.
"""
import json
import copy

# Mevcut notebook'u yukle
with open('C:\Users\muham\Desktop\git_projects\multimodal_rag_project\rag_pro.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Output kabin
out = {
    "cells": [],
    "metadata": nb["metadata"],
    "nbformat": nb["nbformat"],
    "nbformat_minor": nb["nbformat_minor"],
}


def md(text):
    """Markdown hucre"""
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.split("\n") if "\n" in text else [text],
    }


def code(src, outputs=None):
    """Code hucre"""
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": outputs or [],
        "source": src.split("\n") if "\n" in src else [src],
    }


# ---------------------------------------------------------------------------
# Section 1: Title and overview
# ---------------------------------------------------------------------------

out["cells"].append(md("""# Multimodal RAG Pipeline

Bu notebook attention-is-all-you-need paperi uzerinde calisan bir multimodal RAG pipeline'i kurar.

## Mimari
1. **Ingestion** - `unstructured` ile PDF'den text + tablo + image cikar
2. **Chunking** - title-based chunking + yetim tablo birlestirme
3. **Summarization** - tablo/image iceren chunklari Groq (llama-4-scout multimodal) ile ozetle
4. **Embedding** - Cohere `embed-english-v3.0` (1024-dim)
5. **Vector store** - Qdrant (Docker, cosine)
6. **Hybrid retrieval** - BM25 + Dense, LangChain `EnsembleRetriever` (ic RRF)
7. **Multi-query** - Groq ile 4 alternatif sorgu uret (RAG-Fusion)
8. **Outer RRF** - 5 sorgunun siralamalarini birlestir
9. **Reranking** - Cohere `rerank-english-v3.0` cross-encoder
10. **Generation** - Groq multimodal ile cevap uret
11. **Memory** - history-aware query rewriting
12. **Evaluation** - custom LLM-as-judge metrics (faithfulness, relevancy, precision, recall)
13. **Ablation** - pipeline parcalarini ac/kapat karsilastir"""))


# ---------------------------------------------------------------------------
# Section 2: Setup - mevcut hucrelerin imports
# ---------------------------------------------------------------------------

out["cells"].append(md("## 1. Setup ve imports"))

# Mevcut notebook'un ilk 2 hucresini (imports + load_dotenv) aynen kopyala
for c in nb["cells"][:2]:
    out["cells"].append(copy.deepcopy(c))


# ---------------------------------------------------------------------------
# Section 3: Ingestion - mevcut hucreler
# ---------------------------------------------------------------------------

out["cells"].append(md("## 2. Ingestion - PDF'den text + tablo + image cikar"))

# Mevcut hucreler 2-6 (partition + analiz)
for c in nb["cells"][2:7]:
    out["cells"].append(copy.deepcopy(c))


# ---------------------------------------------------------------------------
# Section 4: Chunking
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 3. Chunking

`chunk_by_title` ile baslik tabanli chunking yapiyoruz. Parametreler:
- `max_characters=3000` - cok buyuk chunk olusmasin
- `new_after_n_chars=2400` - ideal chunk uzunlugu
- `combine_text_under_n_chars=500` - kucuk parcalari birlestir"""))

# Hucreler 7-10 (chunk_by_title + content_types)
for c in nb["cells"][7:11]:
    out["cells"].append(copy.deepcopy(c))


# ---------------------------------------------------------------------------
# Section 5: Yetim tablo birlestirme
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 4. Yetim tablo birlestirme

Bazen bir tablo tek basina bir chunk olarak ayrilir (Title elementi olmadan). Bu durumlarda
tabloyu onceki chunk'la birlestirip context'i koruyoruz."""))

# Hucreler 11-13 (merge_orphan_tables)
for c in nb["cells"][11:14]:
    out["cells"].append(copy.deepcopy(c))


# ---------------------------------------------------------------------------
# Section 6: Extract tables/images helper functions
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 5. Tablo ve image cikarma yardimci fonksiyonlari

Her chunk icin tablolari HTML stringi, image'leri base64 olarak topla."""))

# Hucreler 14-16 (extract_tables, extract_images)
for c in nb["cells"][14:17]:
    out["cells"].append(copy.deepcopy(c))


# ---------------------------------------------------------------------------
# Section 7: Summarization
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 6. Summarization (multimodal)

Tablo veya image iceren chunklar icin Groq llama-4-scout ile ozetle. Bu ozet hem dense
retrieval'da hem BM25'te `page_content` olarak kullanilacak. Orijinal `raw_text`,
`table_htmls`, `images_b64` metadata'da saklanir - generation'da onlari LLM'e gondereiriz.

Prompt'ta acik bir kural: "Here is a summary" gibi giris ifadeleri kullanma."""))

# Hucre 17 (summarize_chunk) - max_tokens parametresi ekle
summarize_cell = copy.deepcopy(nb["cells"][17])
src = "".join(summarize_cell["source"])
# max_tokens ve temperature parametreleri ekle
src = src.replace(
    'model="meta-llama/llama-4-scout-17b-16e-instruct",\n        messages=messages\n    )',
    'model="meta-llama/llama-4-scout-17b-16e-instruct",\n        messages=messages,\n        max_tokens=500,\n        temperature=0.3\n    )'
)
summarize_cell["source"] = src.split("\n")
# satir sonlarini geri ekle (son hariç)
summarize_cell["source"] = [line + "\n" for line in src.split("\n")]
if summarize_cell["source"]:
    summarize_cell["source"][-1] = summarize_cell["source"][-1].rstrip("\n")
out["cells"].append(summarize_cell)


# ---------------------------------------------------------------------------
# Section 8: Document olusturma
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 7. Chunklari LangChain Document'a cevir

- `page_content`: arama icin (text-only ise chunk.text, multimodal ise summary)
- `metadata.raw_text`: generation icin orijinal text
- `metadata.table_htmls`: tablolar
- `metadata.images_b64`: imagelar
- `metadata.chunk_index`: documents listesindeki konum (RRF icin gerekli)"""))

# Hucre 18 (chunks_to_document) - chunk_index ekle
doc_cell = copy.deepcopy(nb["cells"][18])
src = "".join(doc_cell["source"])
src = src.replace(
    '"source":chunk.metadata.filename',
    '"source":chunk.metadata.filename,\n                "chunk_index":len(documents)'
)
doc_cell["source"] = [line + "\n" for line in src.split("\n")]
if doc_cell["source"]:
    doc_cell["source"][-1] = doc_cell["source"][-1].rstrip("\n")
out["cells"].append(doc_cell)


# Hucre 19 (documents=chunks_to_document(chunks))
out["cells"].append(copy.deepcopy(nb["cells"][19]))


# ---------------------------------------------------------------------------
# Section 9: Pickle save/load
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 8. Documents'i pickle ile kaydet

LLM cagrilari pahali, bir kere uretip diske kaydedelim. Sonraki calistirmalarda
yuklemek yeterli."""))

out["cells"].append(code("""import pickle
from pathlib import Path

Path("data/processed").mkdir(parents=True, exist_ok=True)

with open("data/processed/documents.pkl", "wb") as f:
    pickle.dump(documents, f)
print(f"Kaydedildi: {len(documents)} Document")"""))

out["cells"].append(md("Bir sonraki calistirmada bu hucreyi calistirip yukleyebilirsin (yukaridakini calistirma):"))

out["cells"].append(code("""import pickle
with open("data/processed/documents.pkl", "rb") as f:
    documents = pickle.load(f)
print(f"Yuklendi: {len(documents)} Document")"""))


# ---------------------------------------------------------------------------
# Section 10: Multimodal Document'lari incele
# ---------------------------------------------------------------------------

out["cells"].append(md("Multimodal chunklarin summary'lerini gor:"))

out["cells"].append(code("""for i, d in enumerate(documents):
    if d.metadata["has_visual"]:
        n_tables = len(d.metadata["table_htmls"])
        n_images = len(d.metadata["images_b64"])
        print(f"--- Doc {i} (T:{n_tables}, I:{n_images}) ---")
        print(d.page_content[:300])
        print()"""))


# ---------------------------------------------------------------------------
# Section 11: Cohere embeddings + Qdrant
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 9. Cohere embeddings ve Qdrant vector store

Cohere `embed-english-v3.0` modeli 1024 boyutlu vektor uretir. Qdrant'a `cosine`
distance ile yaziyoruz.

**Onemli**: Cohere'de `input_type` parametresi var:
- `search_document` - indekslerken (chunklar)
- `search_query` - arama yaparken (kullanici sorgusu)

Aynicontent icin bile farkli vektorler uretir (asymmetric embedding)."""))

out["cells"].append(code("""import cohere
co = cohere.Client()  # COHERE_API_KEY env'den okur

# Test
response = co.embed(
    texts=["test"],
    model="embed-english-v3.0",
    input_type="search_document"
)
print(f"Embedding boyutu: {len(response.embeddings[0])}")"""))


out["cells"].append(code("""from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance

qdrant = QdrantClient(host="localhost", port=6333)
COLLECTION_NAME = "rag_documents"

# Eski varsa temizle (idempotent)
if qdrant.collection_exists(COLLECTION_NAME):
    qdrant.delete_collection(COLLECTION_NAME)

qdrant.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=1024,
        distance=Distance.COSINE,
    ),
)
print(f"Collection hazir: {COLLECTION_NAME}")"""))


# ---------------------------------------------------------------------------
# Section 12: Embed and upload
# ---------------------------------------------------------------------------

out["cells"].append(md("Tum dokumanlari embed et ve Qdrant'a yaz:"))

out["cells"].append(code("""# Embed
texts = [doc.page_content for doc in documents]
response = co.embed(
    texts=texts,
    model="embed-english-v3.0",
    input_type="search_document",
)
vectors = response.embeddings
print(f"Uretilen vektor: {len(vectors)} x {len(vectors[0])}")"""))


out["cells"].append(code("""from qdrant_client.http.models import PointStruct
import uuid

points = []
for i, (doc, vector) in enumerate(zip(documents, vectors)):
    points.append(PointStruct(
        id=str(uuid.uuid4()),
        vector=vector,
        payload={
            "chunk_index": i,
            "page_content": doc.page_content,
            **doc.metadata,
        }
    ))

qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
info = qdrant.get_collection(COLLECTION_NAME)
print(f"Yazildi: {info.points_count} point")"""))


# ---------------------------------------------------------------------------
# Section 13: BM25
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 10. BM25 sparse retrieval

Dense embedding anlami yakalar, BM25 kelimeleri yakalar. Ikisi farkli sorgularda parlar:
- "BLEU score 28.4" - BM25 keskin yakalar
- "translation quality" - dense embedding alakali bulur

Stop word'leri tokenize ederken cikariyoruz, kucuk corpus'ta IDF'in dengeleyemedigi
gurultu olusturuyorlardi.

**Not**: Burada hem `rank_bm25` ile manuel hem de LangChain'in `BM25Retriever`'i ile
calistik. LangChain wrapper'i `EnsembleRetriever` ile entegrasyon icin gerekli."""))

out["cells"].append(code("""import re

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did",
    "what", "which", "who", "whom", "this", "that", "these", "those",
    "and", "or", "but", "if", "then", "of", "in", "on", "at", "by",
    "for", "to", "from", "with", "as", "about", "against",
    "i", "me", "my", "we", "our", "you", "your", "it", "its",
    "how", "why", "when", "where",
    "can", "could", "would", "should", "may", "might", "will", "shall",
    "not", "no", "nor", "so", "than",
}

def simple_tokenize(text: str) -> list[str]:
    text = text.lower()
    tokens = re.findall(r"\\b\\w+\\b", text)
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]"""))


out["cells"].append(code("""from rank_bm25 import BM25Okapi

tokenized_corpus = [simple_tokenize(doc.page_content) for doc in documents]
bm25 = BM25Okapi(tokenized_corpus)
print(f"BM25 indeksi: {len(tokenized_corpus)} dokuman")"""))


# ---------------------------------------------------------------------------
# Section 14: LangChain wrappers + EnsembleRetriever
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 11. Hybrid retrieval (LangChain EnsembleRetriever)

Qdrant collection'imizi `QdrantVectorStore` ile LangChain interface'ine sariyoruz.
BM25 icin `BM25Retriever`. Sonra ikisini `EnsembleRetriever` ile birlestiriyoruz.
EnsembleRetriever icinde RRF kullanir."""))

out["cells"].append(code("""from langchain_cohere import CohereEmbeddings
from langchain_qdrant import QdrantVectorStore

embeddings = CohereEmbeddings(model="embed-english-v3.0")

qdrant_vectorstore = QdrantVectorStore(
    client=qdrant,
    collection_name=COLLECTION_NAME,
    embedding=embeddings,
)
print("Qdrant LangChain wrapper hazir")"""))


out["cells"].append(code("""# LangChain v1.x'te EnsembleRetriever langchain_classic'e tasindi
try:
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    from langchain_community.retrievers import EnsembleRetriever

from langchain_community.retrievers import BM25Retriever

bm25_retriever = BM25Retriever.from_documents(documents)
bm25_retriever.k = 10

ensemble = EnsembleRetriever(
    retrievers=[bm25_retriever, qdrant_vectorstore.as_retriever(search_kwargs={"k": 10})],
    weights=[0.5, 0.5],
)
print("Ensemble retriever hazir")"""))


# ---------------------------------------------------------------------------
# Section 15: normalize_doc (Qdrant Document metadata fix)
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 12. Document normalize fonksiyonu

`QdrantVectorStore` Document uretirken payload'umuzu metadata'ya tasimiyor - sadece
`_id` ve `_collection_name` koyuyor. BM25Retriever ise tam metadata uretiyor (orijinal
`documents`'tan geliyor). Bu farki kapatmak icin: page_content'i orijinal documents
listesinde bul, oradan tam metadata'li Document'i don."""))

out["cells"].append(code("""def normalize_doc(doc, documents_list):
    \"\"\"Document'in metadata'sini garantile - hangi retriever'dan geldi olursa olsun.\"\"\"
    if "chunk_index" in doc.metadata:
        return doc
    for original in documents_list:
        if original.page_content == doc.page_content:
            return original
    return doc"""))


# ---------------------------------------------------------------------------
# Section 16: Multi-query generation
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 13. Multi-query uretme (RAG-Fusion pattern)

Tek bir sorgu yerine LLM'e 4 alternatif urettiriyoruz. Her biri farkli yaklasimla
ayni soruyu soruyor. Bu sayede:
- "what is X" - genel tanim
- "how does X work" - mekanizma
- "X applications" - kullanim alanlari
- "X vs Y" - karsilastirma

Tum bu sorgular ensemble'a verilip 5 sirali liste uretilir, sonra dis RRF ile
birlestirilir."""))

out["cells"].append(code("""def generate_multi_queries(query: str, n: int = 4) -> list[str]:
    \"\"\"LLM ile original query'nin n alternatifini uret.\"\"\"
    prompt = f\"\"\"Given the following question, generate {n} alternative versions that approach the same topic from different angles. Each must be a complete, standalone question that could retrieve relevant context.

Original question: "{query}"

Rules:
- Return ONLY the questions, one per line
- No numbering, no bullets, no preamble
- Each question on its own line
- Use varied phrasings: technical, conceptual, specific, broad\"\"\"
    
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.7,
    )
    
    raw = response.choices[0].message.content
    queries = [q.strip() for q in raw.split("\\n") if q.strip()]
    return [query] + queries[:n]"""))


# ---------------------------------------------------------------------------
# Section 17: RRF + rag_fusion_retrieval
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 14. Reciprocal Rank Fusion (RRF)

5 sirali listemiz var (orijinal + 4 alternatif sorgu). Tek bir sirali liste uretmek
icin RRF kullaniyoruz:

```
score(doc) = sum( 1 / (k + rank_in_list_i) )  for each list
```

Birden fazla listede yukari cikan dokuman daha yuksek skor alir - bu **gercekten
alakali** demek.

`k=60` standart, RRF'in original paper'inda onerilmis."""))

out["cells"].append(code("""from collections import defaultdict

def rrf_fusion(rankings: list[list[int]], k: int = 60):
    \"\"\"Birden fazla sirali listeyi RRF ile birlestir.\"\"\"
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, doc_idx in enumerate(ranking):
            scores[doc_idx] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)"""))


out["cells"].append(code("""def rag_fusion_retrieval(query: str, n_queries: int = 5, top_n: int = 15):
    \"\"\"
    Multi-query + ensemble + outer RRF.
    
    Args:
        query: kullanici sorusu
        n_queries: ek alternatif sorgu sayisi (orijinal + n_queries toplam)
        top_n: kac dokuman donulecek
    
    Returns:
        Top N Document objesi listesi
    \"\"\"
    queries = generate_multi_queries(query, n=n_queries)
    
    all_rankings = []
    for q in queries:
        docs = ensemble.invoke(q)
        docs = [normalize_doc(d, documents) for d in docs]
        ranking = [d.metadata["chunk_index"] for d in docs if "chunk_index" in d.metadata]
        all_rankings.append(ranking)
    
    fused = rrf_fusion(all_rankings)
    top_indices = [idx for idx, score in fused[:top_n]]
    return [documents[i] for i in top_indices]"""))


# ---------------------------------------------------------------------------
# Section 18: Reranker
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 15. Reranking (Cohere cross-encoder)

Cross-encoder query ve her chunk'i **birlikte** modele verir, alaka skoru hesaplar.
Embedding model'e gore daha hassas ama yavas/pahali - bu yuzden sadece ensemble'in
getirdigi top N candidate uzerinde calistiriyoruz.

`score_threshold=0.3` kullaniyoruz - alakasiz chunklari LLM'e gondermemek icin."""))

out["cells"].append(code("""def rerank(query: str, docs, top_n: int = 4, score_threshold: float = 0.3):
    \"\"\"
    Cohere reranker ile docs listesini yeniden sirala.
    
    Args:
        query: kullanici sorusu
        docs: ya Document listesi ya da (Document, score) ciftleri
        top_n: en alakali kac chunk donulecek
        score_threshold: bu skorun altindaki chunklar atilir
    
    Returns:
        (Document, relevance_score) ciftleri listesi
    \"\"\"
    # Tuple geldiyse Document'lari ayikla
    if docs and isinstance(docs[0], tuple):
        docs = [d for d, s in docs]
    
    texts = [d.page_content for d in docs]
    
    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=texts,
        top_n=top_n,
    )
    
    reranked = []
    for r in response.results:
        if r.relevance_score >= score_threshold:
            reranked.append((docs[r.index], r.relevance_score))
    
    return reranked"""))


# ---------------------------------------------------------------------------
# Section 19: Generate answer
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 16. Cevap uret (multimodal generation)

Onemli karar: `page_content` arama icindi, **LLM'e `raw_text` gonderiyoruz**. Tablolar
HTML olarak, imagelar base64 olarak gonderilir.

Groq llama-4-scout en fazla 5 image kabul ediyor, MAX_IMAGES capi ile koruyoruz.

Prompt'taki kritik kurallar:
- "Use ONLY the provided context" - hallucination onleme
- "Start with a direct answer" - answer_relevancy icin
- "Then expand with supporting details" - kapsamli ama oz"""))

out["cells"].append(code("""MAX_IMAGES = 5   # Groq llama-4-scout limiti

def generate_answer(query: str, reranked_results: list) -> str:
    \"\"\"
    Args:
        query: kullanici sorusu
        reranked_results: rerank() ciktisi - [(Document, score), ...]
    
    Returns:
        LLM cevabi (string)
    \"\"\"
    context_texts = []
    all_tables = []
    all_images = []
    
    for doc, score in reranked_results:
        raw = doc.metadata.get("raw_text", doc.page_content)
        context_texts.append(raw)
        
        tables = doc.metadata.get("table_htmls", [])
        all_tables.extend(tables)
        
        images = doc.metadata.get("images_b64", [])
        all_images.extend(images)
    
    # Image cap
    if len(all_images) > MAX_IMAGES:
        all_images = all_images[:MAX_IMAGES]
    
    context_block = "\\n\\n---\\n\\n".join(context_texts)
    
    prompt = f\"\"\"You are answering questions about a research paper.

Instructions:
1. Start with a direct, focused answer to the specific question asked.
2. Then expand with supporting details, formulas, and numbers from the context.
3. Use ONLY the provided context. If insufficient, say "The provided context does not contain enough information."
4. Be precise: cite numbers, names, equations exactly as they appear in the context.
5. Do not include preambles like "Based on the context" or "According to the paper".

Context:
{context_block}
\"\"\"
    
    if all_tables:
        prompt += "\\n\\nRelevant tables (HTML):\\n" + "\\n\\n".join(all_tables)
    
    prompt += f"\\n\\nQuestion: {query}\\n\\nAnswer:"
    
    if all_images:
        content_blocks = [{"type": "text", "text": prompt}]
        for b64 in all_images:
            content_blocks.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"}
            })
        messages = [{"role": "user", "content": content_blocks}]
    else:
        messages = [{"role": "user", "content": prompt}]
    
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=messages,
        max_tokens=800,
        temperature=0.2,
    )
    
    return response.choices[0].message.content"""))


# ---------------------------------------------------------------------------
# Section 20: Full pipeline test
# ---------------------------------------------------------------------------

out["cells"].append(md("## 17. Full pipeline test (tek soru)"))

out["cells"].append(code("""query = "What is scaled dot product attention?"

fusion_results = rag_fusion_retrieval(query, n_queries=5, top_n=15)
reranked = rerank(query, fusion_results, top_n=4, score_threshold=0.3)

print(f"LLM'e giden chunk: {len(reranked)}")
print(f"Hangileri: {[d.metadata['chunk_index'] for d, s in reranked]}")
print()

answer = generate_answer(query, reranked)
print("=" * 60)
print("SORU:", query)
print("=" * 60)
print(answer)"""))


# ---------------------------------------------------------------------------
# Section 21: Chat (memory)
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 18. Memory + history-aware query rewriting

Takip sorularini desteklemek icin: kullanici "What about multi-head?" diye sorunca
LLM bunu onceki turn'e dayanarak "What is multi-head attention?" diye yeniden yazsin,
sonra retrieval bu reformulated query ile yapilsin."""))

out["cells"].append(code("""def rewrite_query_with_history(query: str, chat_history: list) -> str:
    \"\"\"
    Onceki konusma baglaminda sorguyu yeniden yaz.
    Eger ilk sorguysa veya bagimsizsa, orijinali don.
    \"\"\"
    if not chat_history:
        return query
    
    history_text = ""
    for turn in chat_history[-4:]:
        role = turn["role"].capitalize()
        history_text += f"{role}: {turn['content']}\\n"
    
    prompt = f\"\"\"Given the following conversation history and a new question, rewrite the new question to be a complete, standalone question that captures the full context.

If the new question is already standalone, return it unchanged.

Conversation history:
{history_text}

New question: {query}

Standalone version (just the question, no preamble):\"\"\"
    
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=200,
        temperature=0.2,
    )
    
    return response.choices[0].message.content.strip()


def chat(query: str, chat_history: list):
    \"\"\"Tek bir kullanici sorusunu isle. Chat history'i guncelle.\"\"\"
    rewritten = rewrite_query_with_history(query, chat_history)
    print(f"Original:  {query}")
    print(f"Rewritten: {rewritten}\\n")
    
    fusion_results = rag_fusion_retrieval(rewritten, n_queries=5, top_n=15)
    reranked = rerank(rewritten, fusion_results, top_n=4, score_threshold=0.3)
    answer = generate_answer(rewritten, reranked)
    
    chat_history.append({"role": "user", "content": query})
    chat_history.append({"role": "assistant", "content": answer})
    
    return answer"""))


out["cells"].append(code("""# Iki turn'luk diyalog testi
chat_history = []

print("=" * 60)
answer1 = chat("What is scaled dot product attention?", chat_history)
print(answer1)

print("\\n" + "=" * 60)
answer2 = chat("What about multi-head?", chat_history)
print(answer2)"""))


# ---------------------------------------------------------------------------
# Section 22: Test set
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 19. Test seti

Evaluation icin paperdan 5 soru + ground truth cevap. Pipeline'i bu sorular uzerinde
calistirip metric'leri olcecegiz."""))

out["cells"].append(code("""test_questions = [
    {
        "question": "What is scaled dot-product attention?",
        "ground_truth": "Scaled dot-product attention computes attention as softmax(QK^T / sqrt(d_k)) * V. It takes queries and keys of dimension d_k and values of dimension d_v. The dot products are scaled by sqrt(d_k) to prevent the softmax function from having extremely small gradients."
    },
    {
        "question": "How many parallel attention heads does the Transformer use?",
        "ground_truth": "The Transformer uses h=8 parallel attention heads, with d_k = d_v = d_model/h = 64."
    },
    {
        "question": "What is the architecture of the Transformer?",
        "ground_truth": "The Transformer follows an encoder-decoder structure. The encoder is composed of a stack of 6 identical layers, each with two sub-layers: a multi-head self-attention mechanism and a position-wise fully connected feed-forward network. The decoder also has 6 layers but with an additional sub-layer for multi-head attention over the encoder output."
    },
    {
        "question": "What BLEU score did the Transformer achieve on English-to-German translation?",
        "ground_truth": "The Transformer (big) achieved a BLEU score of 28.4 on the WMT 2014 English-to-German translation task, surpassing the previous best results including ensembles by more than 2 BLEU."
    },
    {
        "question": "What is the purpose of positional encoding in the Transformer?",
        "ground_truth": "Since the Transformer contains no recurrence and no convolution, positional encodings are added to give the model information about the relative or absolute position of tokens in the sequence. The paper uses sine and cosine functions of different frequencies for positional encoding."
    },
]"""))


# ---------------------------------------------------------------------------
# Section 23: Custom evaluation
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 20. Custom evaluation framework

RAGAS yerine kendi LLM-as-judge metric'lerimizi yaziyoruz. Bagimlilik karmasasi yok,
mantik tamamen seffaf. RAGAS'in tanimlariyla ayni metric'leri olcuyoruz:

### Metric'ler

1. **Faithfulness** - cevap context'e bagli mi? Halusinasyon var mi?
   - LLM'e: "Asagidaki cevaptaki her iddia context'te destek buluyor mu?" (yes/no)
   - Score = supported_claims / total_claims

2. **Answer relevancy** - cevap soruya cevap veriyor mu?
   - LLM'den cevaptan geri 3 soru uret
   - Cohere embedding ile orijinal soruyla cosine similarity hesapla
   - Score = ortalama cosine

3. **Context precision** - getirilen chunklar gercekten faydali mi?
   - Her chunk icin LLM'e: "Bu chunk soruya cevap vermek icin gerekli mi?" (1-10)
   - Score = useful_chunks / total_chunks

4. **Context recall** - ground truth'taki bilgiler context'te var mi?
   - LLM'e: "Ground truth'taki her cumle context'te bulunuyor mu?"
   - Score = found_sentences / total_sentences

### Neden custom?

- RAGAS Python 3.13 + LangChain v1 ile uyumsuz
- Daha az bagimlilik, daha az kirilganlik
- Metric mantigini tam kontrol ediyoruz
- Github icin daha temiz"""))


out["cells"].append(code("""import json
import re
import numpy as np
import time


def _call_llm(prompt: str, max_tokens: int = 300, temperature: float = 0.0) -> str:
    \"\"\"Judge LLM cagrisi - duşuk temperature, deterministik.\"\"\"
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return response.choices[0].message.content


def _embed(text: str) -> np.ndarray:
    \"\"\"Cohere embedding query mode.\"\"\"
    r = co.embed(texts=[text], model="embed-english-v3.0", input_type="search_query")
    return np.array(r.embeddings[0])


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def _parse_yes_no(text: str) -> bool:
    \"\"\"LLM cevabindan yes/no cikar.\"\"\"
    text = text.strip().lower()
    return text.startswith("yes") or "yes" in text[:20]


def _split_sentences(text: str) -> list[str]:
    \"\"\"Basit cumle ayraci - nokta/soru/unlem'e gore.\"\"\"
    sents = re.split(r"(?<=[.!?])\\s+", text.strip())
    return [s for s in sents if len(s) > 10]"""))


out["cells"].append(code("""def evaluate_faithfulness(question: str, answer: str, contexts: list[str]) -> float:
    \"\"\"
    Cevaptaki iddialari sayisalcala, her birinin context'te destek bulup bulmadigini sor.
    Score = destekli_iddia / toplam_iddia
    \"\"\"
    sentences = _split_sentences(answer)
    if not sentences:
        return 0.0
    
    context_block = "\\n\\n".join(contexts)
    supported = 0
    
    for sent in sentences:
        prompt = f\"\"\"You are evaluating whether a statement is supported by the given context.

Context:
{context_block}

Statement: {sent}

Is this statement supported by the context? Answer with only "yes" or "no".\"\"\"
        
        try:
            response = _call_llm(prompt, max_tokens=10)
            if _parse_yes_no(response):
                supported += 1
        except Exception as e:
            print(f"  Warning: faithfulness error - {e}")
    
    return supported / len(sentences)


def evaluate_answer_relevancy(question: str, answer: str, n_generated: int = 3) -> float:
    \"\"\"
    Cevaptan geri sorular uret, embedding ile orijinal soruyla benzerligini olc.
    \"\"\"
    prompt = f\"\"\"Given the following answer, generate {n_generated} questions that this answer could be a response to. Each question on its own line, no numbering.

Answer: {answer}

Questions:\"\"\"
    
    try:
        raw = _call_llm(prompt, max_tokens=200, temperature=0.3)
        generated_qs = [q.strip() for q in raw.split("\\n") if q.strip() and "?" in q]
        if not generated_qs:
            return 0.0
        
        # Orijinal soruyu embed
        original_emb = _embed(question)
        
        # Her uretilen soru icin similarity hesapla
        similarities = []
        for gq in generated_qs[:n_generated]:
            emb = _embed(gq)
            sim = _cosine(original_emb, emb)
            similarities.append(sim)
        
        return float(np.mean(similarities))
    except Exception as e:
        print(f"  Warning: relevancy error - {e}")
        return 0.0


def evaluate_context_precision(question: str, contexts: list[str], ground_truth: str = None) -> float:
    \"\"\"
    Her chunk icin "soruya cevap vermede yararli mi" diye sor.
    Score = useful_chunks / total_chunks
    \"\"\"
    if not contexts:
        return 0.0
    
    useful = 0
    for ctx in contexts:
        ref = ground_truth or "the question"
        prompt = f\"\"\"You are evaluating whether a context chunk is useful for answering a question.

Question: {question}
{f"Expected answer info: {ground_truth}" if ground_truth else ""}

Context chunk:
{ctx[:1500]}

Is this context chunk useful for answering the question? Answer with only "yes" or "no".\"\"\"
        
        try:
            response = _call_llm(prompt, max_tokens=10)
            if _parse_yes_no(response):
                useful += 1
        except Exception as e:
            print(f"  Warning: precision error - {e}")
    
    return useful / len(contexts)


def evaluate_context_recall(ground_truth: str, contexts: list[str]) -> float:
    \"\"\"
    Ground truth'taki her cumlenin context'te bulup bulunmadigini sor.
    Score = found_sentences / total_sentences
    \"\"\"
    gt_sentences = _split_sentences(ground_truth)
    if not gt_sentences:
        return 0.0
    
    context_block = "\\n\\n".join(contexts)
    found = 0
    
    for sent in gt_sentences:
        prompt = f\"\"\"You are checking whether information is present in a given context.

Context:
{context_block}

Statement to check: {sent}

Is the information in this statement (or equivalent) present in the context? Answer with only "yes" or "no".\"\"\"
        
        try:
            response = _call_llm(prompt, max_tokens=10)
            if _parse_yes_no(response):
                found += 1
        except Exception as e:
            print(f"  Warning: recall error - {e}")
    
    return found / len(gt_sentences)"""))


out["cells"].append(code("""def evaluate_pipeline(test_questions: list[dict], retrieve_fn, verbose: bool = True) -> dict:
    \"\"\"
    Verilen retrieve_fn ile pipeline'i tum test sorularinda calistir,
    custom metric'leri olc, ortalamalari don.
    
    Args:
        test_questions: [{"question": ..., "ground_truth": ...}, ...]
        retrieve_fn: question -> [(Document, score), ...]
        verbose: detayli log
    
    Returns:
        {"faithfulness": ..., "answer_relevancy": ..., ...}
    \"\"\"
    per_question_scores = []
    
    for i, item in enumerate(test_questions, 1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        
        if verbose:
            print(f"\\n[{i}/{len(test_questions)}] {question[:60]}...")
        
        # 1. Retrieval
        try:
            retrieved = retrieve_fn(question, top_n=4)
        except TypeError:
            retrieved = retrieve_fn(question)
        
        # 2. Generation
        answer = generate_answer(question, retrieved)
        
        # 3. Contexts cikar
        contexts = [doc.metadata.get("raw_text", doc.page_content) for doc, _ in retrieved]
        
        # 4. Metric'leri olc
        if verbose:
            print("  Olculuyor: faithfulness...", end=" ", flush=True)
        f = evaluate_faithfulness(question, answer, contexts)
        if verbose:
            print(f"{f:.3f}")
        
        if verbose:
            print("  Olculuyor: answer_relevancy...", end=" ", flush=True)
        ar = evaluate_answer_relevancy(question, answer)
        if verbose:
            print(f"{ar:.3f}")
        
        if verbose:
            print("  Olculuyor: context_precision...", end=" ", flush=True)
        cp = evaluate_context_precision(question, contexts, ground_truth)
        if verbose:
            print(f"{cp:.3f}")
        
        if verbose:
            print("  Olculuyor: context_recall...", end=" ", flush=True)
        cr = evaluate_context_recall(ground_truth, contexts)
        if verbose:
            print(f"{cr:.3f}")
        
        per_question_scores.append({
            "question": question,
            "answer": answer,
            "faithfulness": f,
            "answer_relevancy": ar,
            "context_precision": cp,
            "context_recall": cr,
        })
        
        # Rate limit'e takilmamak icin kucuk bir bekleme
        time.sleep(0.5)
    
    # Ortalamalar
    avg = {
        "faithfulness": np.mean([s["faithfulness"] for s in per_question_scores]),
        "answer_relevancy": np.mean([s["answer_relevancy"] for s in per_question_scores]),
        "context_precision": np.mean([s["context_precision"] for s in per_question_scores]),
        "context_recall": np.mean([s["context_recall"] for s in per_question_scores]),
    }
    
    return {"average": avg, "per_question": per_question_scores}"""))


# ---------------------------------------------------------------------------
# Section 24: Ablation study
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 21. Ablation study - pipeline parcalarini karsilastir

Pipeline'i 4 konfigurasyonda olcecegiz:

| Config | Aciklama |
|--------|----------|
| A: dense_only | Sadece Qdrant cosine similarity |
| B: hybrid | + BM25 sparse retrieval (ensemble) |
| C: hybrid_rerank | + Cohere cross-encoder reranking |
| D: full | + Multi-query RAG-Fusion (mevcut full pipeline) |

Her config icin RAGAS-benzeri 4 metric olcup tabloya koyacagiz. CV'ye yazarken
"hybrid retrieval improved context_recall by X% over dense-only" gibi somut iddialar."""))

out["cells"].append(code("""def retrieve_dense_only(query: str, top_n: int = 4):
    \"\"\"Sadece Qdrant similarity search.\"\"\"
    query_vector = co.embed(
        texts=[query],
        model="embed-english-v3.0",
        input_type="search_query"
    ).embeddings[0]
    
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_n,
    )
    
    docs = []
    for point in results.points:
        idx = point.payload["chunk_index"]
        docs.append((documents[idx], point.score))
    return docs


def retrieve_hybrid(query: str, top_n: int = 4):
    \"\"\"Ensemble (BM25 + Dense).\"\"\"
    docs = ensemble.invoke(query)
    docs = [normalize_doc(d, documents) for d in docs][:top_n]
    return [(d, 0.0) for d in docs]


def retrieve_hybrid_rerank(query: str, top_n: int = 4):
    \"\"\"Hybrid + Reranker.\"\"\"
    docs = ensemble.invoke(query)
    docs = [normalize_doc(d, documents) for d in docs]
    return rerank(query, docs, top_n=top_n, score_threshold=0.3)


def retrieve_full(query: str, top_n: int = 4):
    \"\"\"Multi-query + Hybrid + RRF + Rerank.\"\"\"
    fusion_results = rag_fusion_retrieval(query, n_queries=5, top_n=15)
    return rerank(query, fusion_results, top_n=top_n, score_threshold=0.3)"""))


out["cells"].append(code("""configs = {
    "A_dense_only":    retrieve_dense_only,
    "B_hybrid":        retrieve_hybrid,
    "C_hybrid_rerank": retrieve_hybrid_rerank,
    "D_full":          retrieve_full,
}

all_results = {}

for name, retrieve_fn in configs.items():
    print(f"\\n{'=' * 60}")
    print(f"Konfigurasyon: {name}")
    print('=' * 60)
    
    result = evaluate_pipeline(test_questions, retrieve_fn, verbose=True)
    all_results[name] = result
    
    print(f"\\n>>> {name} ortalamalari:")
    for metric, score in result["average"].items():
        print(f"    {metric}: {score:.3f}")"""))


# ---------------------------------------------------------------------------
# Section 25: Comparison table
# ---------------------------------------------------------------------------

out["cells"].append(md("""## 22. Karsilastirma tablosu

Tum konfigurasyonlarin ortalama skorlarini tek tabloda gor."""))

out["cells"].append(code("""import pandas as pd

rows = []
for name, result in all_results.items():
    row = {"config": name}
    row.update({k: round(v, 3) for k, v in result["average"].items()})
    rows.append(row)

df = pd.DataFrame(rows)
print(df.to_string(index=False))

# Sonuclari diske kaydet
df.to_csv("ablation_results.csv", index=False)
print("\\nKaydedildi: ablation_results.csv")"""))


out["cells"].append(md("""## 23. Sonuc analizi ve CV notlari

Yukaridaki tabloda her config'in metric'lerini gorebilirsin. Beklenen pattern:

- **A (dense)**: baseline. Faithfulness orta, recall daha dusuk.
- **B (hybrid)**: BM25 ekleyince spesifik kelimeleri yakalama artar - genelde
  context_recall'da iyilesme gorulur.
- **C (hybrid + rerank)**: Cross-encoder gurultuyu temizler - context_precision'da
  belirgin iyilesme.
- **D (full + multi-query)**: En genis candidate havuzu - context_recall en yuksek,
  ama precision biraz dusebilir.

### CV icin somut iddialar

Sonuclari gordukten sonra su tarz cumleler yazabilirsin:

> "Implemented multimodal RAG pipeline with hybrid retrieval (BM25 + dense),
> multi-query RAG-Fusion, and Cohere cross-encoder reranking. Custom LLM-as-judge
> evaluation showed:
> - Hybrid retrieval improved context_recall by X% over dense-only baseline
> - Reranking improved context_precision from Y to Z
> - Full pipeline achieved faithfulness W (out of 1.0)"

### Iyilestirme alanlari

- `answer_relevancy` dusukse: generation prompt'unda "direct answer first" daha keskin yapilabilir
- `context_recall` dusukse: `n_queries` artirilabilir, MMR ile cesitlilik eklenebilir
- `context_precision` dusukse: rerank `score_threshold` yukseltilebilir"""))


# ---------------------------------------------------------------------------
# Yaz dosyaya
# ---------------------------------------------------------------------------

# Tum hucrelerin source'unu liste formatina cevir (Jupyter format gereksinim)
for cell in out["cells"]:
    if isinstance(cell["source"], str):
        cell["source"] = [cell["source"]]
    elif isinstance(cell["source"], list):
        # Eger satirlar \n ile bitmiyorsa ekle (son satir haric)
        new_source = []
        for i, line in enumerate(cell["source"]):
            if i < len(cell["source"]) - 1 and not line.endswith("\n"):
                new_source.append(line + "\n")
            else:
                new_source.append(line)
        cell["source"] = new_source
    
    # Code hucresine id ekle (nbformat 4.5 ister)
    if "id" not in cell:
        import uuid
        cell["id"] = uuid.uuid4().hex[:8]

# Output dizinine yaz
import os
os.makedirs("/home/claude/output", exist_ok=True)
with open("/home/claude/output/rag_pro.ipynb", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)

print(f"Toplam hucre: {len(out['cells'])}")
print(f"  Markdown: {sum(1 for c in out['cells'] if c['cell_type'] == 'markdown')}")
print(f"  Code:     {sum(1 for c in out['cells'] if c['cell_type'] == 'code')}")
print("Notebook yazildi: /home/claude/output/rag_pro.ipynb")