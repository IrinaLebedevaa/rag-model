import os
from openai import OpenAI
from dotenv import load_dotenv
import numpy as np
import faiss
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
import os

load_dotenv()
client = OpenAI()

def load_documents(path):

    documents = []

    if os.path.isfile(path):

        file_path = path
        try:
            if path.endswith('.docx'):
                loader = Docx2txtLoader(file_path)
            elif path.endswith('.txt'):
                loader = TextLoader(file_path, encoding='utf-8')
            elif path.endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            else:
                print(f"Неподдерживаемый формат файла: {path}")
                return documents

            documents = loader.load()
            print(f"Загружен файл: {path}")

        except Exception as e:
            print(f"Ошибка загрузки {path}: {e}")

    elif os.path.isdir(path):

        for file in os.listdir(path):
            file_path = os.path.join(path, file)

            try:
                if file.endswith('.docx'):
                    loader = Docx2txtLoader(file_path)
                elif file.endswith('.txt'):
                    loader = TextLoader(file_path, encoding='utf-8')
                elif file.endswith('.pdf'):
                    loader = PyPDFLoader(file_path)
                else:
                    print(f"Пропущен файл неподдерживаемого формата: {file}")
                    continue
                documents.extend(loader.load())
                print(f"Загружен файл: {file}")
            except Exception as e:
                print(f"Ошибка загрузки: {file}: {e}")
    else:
        print(f"Путь не существует: {path}")

    return documents



documents = load_documents("proba.docx")

print(f"Загружено документов: {len(documents)}")


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", "!", "?", " "]
)
chunks = splitter.split_documents(documents)
texts = [chunk.page_content for chunk in chunks]

print(f"Создано фрагментов: {len(texts)}")

if len(texts) == 0:
    print("Нет текста для обработки")
    exit()

embeddings = []
for text in texts:
    emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    ).data[0].embedding
    embeddings.append(emb)

embeddings = np.array(embeddings).astype("float32")


index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

print("Индекс готов! Можно искать ответы.")

def query_rewriting(user_query):
    system_prompt = """
    Ты ассистент, который улучшает пользовательские запросы перед поиском по базе знаний.
    Твоя задача — переписать вопрос так, чтобы он был самодостаточным и точным,
    но не добавляй ничего, чего пользователь не говорил. 
    Если нужно, замени местоимения (например, "он", "это") на конкретные сущности из контекста.
    Отвечай только переписанным запросом, без пояснений.
    """

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_query}
    ]

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.1
    )

    rewritten_query = response.choices[0].message.content.strip()
    return rewritten_query

def answer_question(query, k=3, use_rewrite=True):
    if use_rewrite:
        query = query_rewriting(query)
    else:
        query = query
    query_emb = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    ).data[0].embedding
    D, I = index.search(np.array([query_emb]).astype("float32"), k)
    valid = [i for i in I[0] if i != -1]
    if not valid:
        return "Ничего релевантного не найдено."

    retrieved_texts = [texts[i] for i in valid]

    context = "\n\n".join(retrieved_texts)

    prompt = f"""
Ты умный помощник. Используй информацию только из контекста, чтобы ответить на вопрос. Если не уверен - скажи, что не уверен.

Контекст:
{context}

Вопрос: {query}

Ответ:
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}]
    )

    print("Найден контекст:")
    for doc in retrieved_texts:
        print("—", doc[:200], "...\n")

    print("🤖 Ответ:", response.choices[0].message.content)


answer_question("Как сделать заморозку из клюквы?")
