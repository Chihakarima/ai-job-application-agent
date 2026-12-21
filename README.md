# 🤖 AI Job Application Agent

Agent IA qui **évalue la compatibilité entre un CV et une offre d'emploi** : score de correspondance, compétences manquantes et recommandations concrètes pour améliorer la candidature.

Construit avec **LangGraph**, un **RAG hybride** (ChromaDB + BM25), une **recherche web** (Tavily) et une interface **Streamlit**.

---

## ✨ Fonctionnalités

- 📄 **Import du CV** (PDF ou texte) et de l'offre d'emploi
- 🎯 **Score de compatibilité** CV / offre
- 🧩 **Compétences manquantes** et compétences communes
- 💡 **Conseils personnalisés** pour améliorer la candidature
- 📚 **RAG hybride** : recherche sémantique (ChromaDB) + recherche lexicale (BM25) sur une base de connaissances métier
- 🌐 **Recherche web** via Tavily pour compléter les informations sur le poste
- 💬 **Mémoire conversationnelle** entre les échanges
- 📊 **Suivi des performances** : latence, tokens, erreurs et traces de chaque exécution

---

## 🧠 Architecture de l'agent (LangGraph)

```
            ┌──────────┐
  START ──▶ │ planner  │  planifie les étapes et choisit les outils
            └────┬─────┘
                 ▼
            ┌──────────┐
            │  agent   │──────────────┐
            └────┬─────┘              │
                 ▼                    │
            ┌──────────┐              │
            │  tools   │  CV, offre,  │
            └────┬─────┘  RAG, web    │
                 ▼                    ▼
            ┌──────────────────────────┐
            │        reviewer          │  vérifie que les outils ont réussi
            └────┬──────────────┬──────┘
                 │ insuffisant  │ validé
                 ▼              ▼
          ┌─────────────┐  ┌──────────────┐
          │ agent_retry │  │ final_answer │ ──▶ END
          └─────────────┘  └──────────────┘
```

| Nœud | Rôle |
|---|---|
| `planner` | Analyse la demande et établit un plan d'action |
| `agent` | Exécute le plan et décide d'appeler des outils |
| `tools` | Outils CV / offre, base de connaissances (RAG), recherche web |
| `reviewer` | Vérifie que les outils requis ont été exécutés sans erreur |
| `agent_retry` | Relance l'agent les outils manquants ou en échec (2 essais maximum) |
| `final_answer` | Produit la réponse finale structurée |

---

## 🛠️ Technologies

| Domaine | Outils |
|---|---|
| Agent & LLM | LangGraph, LangChain, Groq |
| RAG | ChromaDB, BM25 (`rank-bm25`), embeddings Ollama `nomic-embed-text` |
| Recherche web | Tavily |
| Interface | Streamlit |
| Qualité & déploiement | pytest, GitHub Actions, Docker |

---

## 📁 Structure du projet

```
ai-job-application-agent/
├── agent/
│   ├── graph.py          # Graphe LangGraph (planner, agent, tools, reviewer, retry, final_answer)
│   └── llm.py            # Configuration du LLM (Groq)
├── rag/
│   ├── build_rag.py      # Construction de l'index ChromaDB
│   └── retriever.py      # Recherche hybride ChromaDB + BM25
├── tools/
│   ├── cv_tools.py       # Analyse du CV, score, compétences, conseils
│   ├── job_tools.py      # Outils liés à l'offre d'emploi
│   └── web_tools.py      # Recherche web (Tavily)
├── data/
│   ├── cv.txt            # Exemple de CV
│   ├── job_offer.txt     # Exemple d'offre
│   └── knowledge/        # Base de connaissances métier
├── history/              # Historique des exécutions et des conversations
├── tests/                # Tests pytest
├── app.py                # Interface Streamlit
├── main.py               # Lancement en ligne de commande
├── Dockerfile
└── requirements.txt
```

---

## 🚀 Installation et lancement

### 1. Cloner le projet

```bash
git clone https://github.com/Chihakarima/ai-job-application-agent.git
cd ai-job-application-agent
```

### 2. Installer les dépendances

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

### 3. Configurer les clés API

Créer un fichier `.env` à la racine :

```env
GROQ_API_KEY=votre_cle_groq
TAVILY_API_KEY=votre_cle_tavily
```

Les embeddings utilisent **Ollama** en local :

```bash
ollama pull nomic-embed-text
```

### 4. Construire la base de connaissances (RAG)

```bash
python rag/build_rag.py
```

### 5. Lancer l'application

```bash
streamlit run app.py
```

Puis ouvrir **http://localhost:8501**.

### 🐳 Avec Docker

```bash
docker build -t ai-job-agent .
docker run -p 8501:8501 --env-file .env ai-job-agent
```

---

## ✅ Tests

```bash
python -m pytest -v
```

Les tests sont lancés automatiquement à chaque `push` grâce à **GitHub Actions**.

---

## 👩‍💻 Auteure

**Karima Chiha** – Élève ingénieure en Génie Informatique, spécialité IA & Data Science
[LinkedIn](https://linkedin.com/in/karima-chiha-815b43412)
