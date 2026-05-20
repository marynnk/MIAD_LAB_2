import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import shutil

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

long_text = (
    "У 2045 році світ занурився у цифрову антиутопію. Корпорації взяли під контроль "
    "не лише економіку, а й людську свідомість. Головний герой, колишній інженер Марк, "
    "живе у підземному місті Новий Едем — останньому притулку тих, хто відмовився від "
    "нейроімплантів. Його основна мета — знайти втрачений архів даних свого батька, "
    "який містить коди доступу до системи життєзабезпечення поверхні. Без цих кодів "
    "поверхня залишається смертельно небезпечною зоною радіаційного забруднення. "
    "Під час небезпечної подорожі крізь покинуті тунелі Марк зустрічає Сару, лідера "
    "повстанців «Тіні майбутнього». Сара переконана, що порятунок криється не в кодах, "
    "а в руйнуванні центрального сервера корпорації. Вони виявляють, що корпорація "
    "'Aethelgard' використовує штучний інтелект для масової маніпуляції спогадами "
    "громадян через нейроімпланти. Саме цей ШІ стирає будь-які спогади про вільне "
    "минуле, роблячи людей слухняними. Вирішальна битва відбувається в центрі "
    "управління корпорації, розташованому на 200-метровій висоті у вежі Aethelgard. "
    "Там Марк повинен вибрати між особистою помстою за смерть батька та порятунком "
    "залишків екосистеми Землі. Зрештою він активує протокол самознищення ШІ. "
    "Ключовий код доступу виявився зашифрованим у ДНК Марка — спадщина батька, "
    "що стало несподіваним відкриттям для всіх учасників подій."
)

questions = [
    "Де живе головний герой Марк?",
    "Як називається повстанська група Сари?",
    "Яка корпорація маніпулює спогадами?",
    "Де відбулася вирішальна битва?",
    "Де виявився зашифрованим ключ доступу?",
]

answers = [
    "Новий Едем",
    "Тіні майбутнього",
    "Aethelgard",
    "центр управління корпорації",
    "ДНК Марка",
]

print("=" * 60)
print("ЗАВДАННЯ 1 — Текст та питання")
print("=" * 60)
print(f"Довжина тексту: {len(long_text)} символів\n")
for i, (q, a) in enumerate(zip(questions, answers), 1):
    print(f"Питання {i}: {q}\n  Відповідь: {a}")

print("\n[Завантаження моделі ембедингів all-MiniLM-L6-v2…]")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Модель завантажена.")

def clean_chroma(path: str):
    if os.path.exists(path):
        shutil.rmtree(path)

def make_chroma(docs: list[Document], path: str) -> Chroma:
    clean_chroma(path)
    return Chroma.from_documents(docs, embeddings, persist_directory=path)

def context_recall(db: Chroma, qs: list[str], ans: list[str], k: int = 3) -> float:
    found = 0
    for q, a in zip(qs, ans):
        results = db.similarity_search(q, k=k)
        if any(a.lower() in r.page_content.lower() for r in results):
            found += 1
    return found / len(qs)

def avg_distance(db: Chroma, qs: list[str], k: int = 3) -> float:
    dists = []
    for q in qs:
        results = db.similarity_search_with_score(q, k=k)
        dists.extend(score for _, score in results)
    return float(np.mean(dists)) if dists else 0.0

print("\n" + "=" * 60)
print("ЗАВДАННЯ 2 — Стратегії чанкінгу")
print("=" * 60)

fixed_no_ov_docs = RecursiveCharacterTextSplitter(
    chunk_size=150, chunk_overlap=0
).create_documents([long_text])

fixed_with_ov_docs = RecursiveCharacterTextSplitter(
    chunk_size=150, chunk_overlap=50
).create_documents([long_text])

semantic_splitter = SemanticChunker(
    embeddings, breakpoint_threshold_type="percentile"
)
semantic_docs = semantic_splitter.create_documents([long_text])

print(f"Fixed (No Overlap) : {len(fixed_no_ov_docs)} чанків")
print(f"Fixed (Overlap 50) : {len(fixed_with_ov_docs)} чанків")
print(f"Semantic Chunking  : {len(semantic_docs)} чанків")

for label, docs in [
    ("Fixed (No Overlap)", fixed_no_ov_docs),
    ("Fixed (With Overlap)", fixed_with_ov_docs),
    ("Semantic Chunking", semantic_docs),
]:
    print(f"\n--- {label} ---")
    for i, d in enumerate(docs):
        print(f"  [{i}] {repr(d.page_content[:80])}{'…' if len(d.page_content) > 80 else ''}")

db_no_ov    = make_chroma(fixed_no_ov_docs,   "chroma_dbs/fixed_no_ov")
db_with_ov  = make_chroma(fixed_with_ov_docs,  "chroma_dbs/fixed_with_ov")
db_semantic = make_chroma(semantic_docs,        "chroma_dbs/semantic")

cr_no_ov    = context_recall(db_no_ov,    questions, answers)
cr_with_ov  = context_recall(db_with_ov,  questions, answers)
cr_semantic = context_recall(db_semantic, questions, answers)

ad_no_ov    = avg_distance(db_no_ov,    questions)
ad_with_ov  = avg_distance(db_with_ov,  questions)
ad_semantic = avg_distance(db_semantic, questions)

results_df = pd.DataFrame([
    {"Strategy": "Fixed (No Overlap)",         "Params": "150/0",  "Chunks": len(fixed_no_ov_docs),   "Avg Distance": round(ad_no_ov, 4),    "Context Recall": cr_no_ov},
    {"Strategy": "Fixed (With Overlap)",        "Params": "150/50", "Chunks": len(fixed_with_ov_docs),  "Avg Distance": round(ad_with_ov, 4),   "Context Recall": cr_with_ov},
    {"Strategy": "Semantic Chunking (95 pct)",  "Params": "auto",   "Chunks": len(semantic_docs),        "Avg Distance": round(ad_semantic, 4),  "Context Recall": cr_semantic},
])

print("\n" + "=" * 60)
print("ТАБЛИЦЯ ПОРІВНЯННЯ СТРАТЕГІЙ")
print("=" * 60)
print(results_df.to_string(index=False))
results_df.to_csv("chunking_results.csv", index=False)
print("\nЗбережено: chunking_results.csv")

print("\n" + "=" * 60)
print("ЗАВДАННЯ 3 — Графіки")
print("=" * 60)

overlaps = list(range(0, 160, 10))

def sweep_overlap(chunk_size: int, overlaps: list[int]) -> list[float]:
    recalls = []
    for ov in overlaps:
        if ov >= chunk_size:
            recalls.append(recalls[-1] if recalls else 0.0)
            continue
        docs = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=ov
        ).create_documents([long_text])
        path = f"chroma_dbs/sweep_{chunk_size}_{ov}"
        db = make_chroma(docs, path)
        recalls.append(context_recall(db, questions, answers))
    return recalls

print("Розраховую залежність Context Recall від chunk_overlap…")
cr_500 = sweep_overlap(500, overlaps)
cr_200 = sweep_overlap(200, overlaps)
cr_sem  = [cr_semantic] * len(overlaps)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(overlaps, cr_500, "b-o", label="Fixed 500", linewidth=2)
ax.plot(overlaps, cr_200, "r-s", label="Fixed 200", linewidth=2)
ax.plot(overlaps, cr_sem,  "g--", label="Semantic (Reference)", linewidth=2)
ax.set_xlabel("Розмір перекриття (символи)", fontsize=12)
ax.set_ylabel("Context Recall", fontsize=12)
ax.set_title("Залежність Context Recall від Chunk Overlap", fontsize=13)
ax.legend()
ax.set_ylim(-0.05, 1.05)
ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("plot_recall_vs_overlap.png", dpi=150)
plt.close()
print("Збережено: plot_recall_vs_overlap.png")

sizes = [500, 400, 300, 200, 150, 100, 75, 50, 30, 15]
degradation_recalls = []
print("Пошук точки деградації (зменшення розміру блоку)…")
for sz in sizes:
    docs = RecursiveCharacterTextSplitter(
        chunk_size=sz, chunk_overlap=0
    ).create_documents([long_text])
    path = f"chroma_dbs/degrad_{sz}"
    db = make_chroma(docs, path)
    cr = context_recall(db, questions, answers)
    degradation_recalls.append(cr)
    print(f"  Size: {sz:4d} | Recall: {cr:.2f}")

critical = None
for sz, cr in zip(sizes, degradation_recalls):
    if cr == 0.0 and critical is None:
        critical = sz

fig2, ax2 = plt.subplots(figsize=(10, 5))
ax2.plot(sizes, degradation_recalls, "r-o", linewidth=2, markersize=7)
if critical:
    ax2.axvline(x=critical, color="gray", linestyle="--", label=f"Критична межа ({critical})")
ax2.set_xlabel("Розмір чанка (символи)", fontsize=12)
ax2.set_ylabel("Context Recall", fontsize=12)
ax2.set_title("Точка деградації: Recall при зменшенні розміру чанка (Overlap = 0)", fontsize=12)
ax2.invert_xaxis()
ax2.legend()
ax2.set_ylim(-0.05, 1.05)
ax2.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("plot_degradation.png", dpi=150)
plt.close()

print("\n" + "=" * 60)
print("ЗАВДАННЯ 4 — Аналіз результатів")
print("=" * 60)

tokens_approx = {
    "Fixed (No Overlap)":   sum(len(d.page_content.split()) for d in fixed_no_ov_docs),
    "Fixed (With Overlap)": sum(len(d.page_content.split()) for d in fixed_with_ov_docs),
    "Semantic Chunking":    sum(len(d.page_content.split()) for d in semantic_docs),
}
print("\nПриблизна кількість токенів у top-3 чанках на запит:")
for strat, total_tok in tokens_approx.items():
    avg_chunk_tokens = total_tok / max(1, {"Fixed (No Overlap)": len(fixed_no_ov_docs),
                                           "Fixed (With Overlap)": len(fixed_with_ov_docs),
                                           "Semantic Chunking": len(semantic_docs)}[strat])
    print(f"  {strat}: ~{avg_chunk_tokens:.0f} токенів/чанк × 3 = ~{avg_chunk_tokens*3:.0f} на запит")

analysis = {
    "Інформаційна щільність": (
        "Семантичне розбиття формує чанки за тематичними межами, тому кожен фрагмент "
        "містить завершену думку без зайвого шуму. Фіксоване розбиття може 'розрізати' "
        "речення, додаючи до чанку нерелевантний хвіст попередньої теми."
    ),
    "Проблема втраченої середини (Lost in the Middle)": (
        "Overlap дійсно допомагає: сутності, що опиняються на межі двох чанків, "
        "потрапляють у перекриваючу частину і зберігають зв'язок з контекстом. "
        "При overlap=0 вони можуть розірватися між чанками і стати нерозпізнаваними."
    ),
    "Економічна ефективність": (
        "Семантичне розбиття дає менше, але змістовніших чанків. Менша кількість "
        "нерелевантних токенів потрапляє у контекст LLM → менше витрат на API. "
        "Фіксоване з overlap збільшує кількість чанків та дублює токени (на ~33% "
        "більше при overlap=50/size=150), що підвищує вартість."
    ),
}

for topic, text in analysis.items():
    print(f"\n{topic}:\n  {text}")

print("\n" + "=" * 60)

