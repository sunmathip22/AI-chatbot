import os
import re
import json
import math
import random
import shutil
import time
import difflib
import traceback
import urllib.request
import urllib.error

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

# Optional imports with graceful fallbacks
try:
    from pypdf import PdfReader
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        # pyrefly: ignore[missing-import]
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:
        RecursiveCharacterTextSplitter = None

try:
    from langchain_ollama import OllamaLLM
    HAS_LANGCHAIN_OLLAMA = True
except ImportError:
    HAS_LANGCHAIN_OLLAMA = False

try:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader
    from langchain_community.embeddings import SentenceTransformerEmbeddings
    from langchain_community.vectorstores import Chroma
    HAS_CHROMA = True
except Exception:
    HAS_CHROMA = False

# Paths configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
CHROMA_PATH = os.path.join(BASE_DIR, "chromadb_data")
UPLOADS_PATH = os.path.join(BASE_DIR, "uploads")
STORE_FILE = os.path.join(CHROMA_PATH, "documents_store.json")

# Try loading .env from BASE_DIR first (complete backend config), then PROJECT_ROOT
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(BASE_DIR, ".env"), override=False)
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"), override=False)
except ImportError:
    pass

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "qwen2.5:1.5b"
DEFAULT_EMBEDDING_MODEL_NAME = "embeddinggemma-2"
DEFAULT_GROQ_FALLBACK_MODEL = ""
DEFAULT_PROJECT_NAME = "BizBot"
DEFAULT_PROJECT_DESCRIPTION = "Your 24/7 Business Assistant"

def get_project_name() -> str:
    return os.getenv("PROJECT_NAME", DEFAULT_PROJECT_NAME).strip() or DEFAULT_PROJECT_NAME

def get_project_description() -> str:
    return os.getenv("PROJECT_DESCRIPTION", DEFAULT_PROJECT_DESCRIPTION).strip()

def get_model_type() -> str:
    return "SLM (Small Language Model)"

def get_ollama_base_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL).rstrip("/")

def get_configured_model() -> str:
    return os.getenv("MODEL_NAME", DEFAULT_MODEL_NAME).strip()

def get_embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL_NAME", DEFAULT_EMBEDDING_MODEL_NAME).strip()

def get_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "").strip()

def get_groq_fallback_model() -> str:
    return os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_GROQ_FALLBACK_MODEL).strip()

# Module-level variables for compatibility
PROJECT_NAME = get_project_name()
PROJECT_DESCRIPTION = get_project_description()
MODEL_TYPE = get_model_type()
OLLAMA_BASE_URL = get_ollama_base_url()
MODEL_NAME = get_configured_model()
EMBEDDING_MODEL_NAME = get_embedding_model_name()
GROQ_API_KEY = get_groq_api_key()
GROQ_FALLBACK_MODEL = get_groq_fallback_model()

# Retrieval, Routing & Generation Settings (.env)
DEFAULT_SIMILARITY_THRESHOLD = 0.35
DEFAULT_TOP_K = 3
DEFAULT_TOP_K_LIST = 4
DEFAULT_CHUNK_SIZE = 200
CHUNK_OVERLAP_DEFAULT = 30
DEFAULT_CHUNK_OVERLAP = 30
DEFAULT_NUM_CTX = 1536
DEFAULT_NUM_PREDICT = 100
DEFAULT_NUM_PREDICT_LIST = 180
DEFAULT_TEMPERATURE = 0.2
DEFAULT_KEEP_ALIVE = "30m"
DEFAULT_OLLAMA_TIMEOUT = 180
DEFAULT_HYBRID_VECTOR_WEIGHT = 0.6
DEFAULT_HYBRID_KEYWORD_WEIGHT = 0.4
DEFAULT_RERANK_FETCH_N = 6
DEFAULT_DIRECT_FACT_SCORE_THRESHOLD = 0.55

# Internal development performance diagnostics (never exposed to normal chat UI)
_last_perf_metrics: dict[str, float | int] = {
    "embed_ms": 0.0,
    "chroma_ms": 0.0,
    "load_s": 0.0,
    "prompt_eval_s": 0.0,
    "eval_s": 0.0,
    "prompt_tokens": 0,
    "eval_tokens": 0,
}

def get_similarity_threshold() -> float:
    try:
        return float(os.getenv("SIMILARITY_THRESHOLD", str(DEFAULT_SIMILARITY_THRESHOLD)))
    except ValueError:
        return DEFAULT_SIMILARITY_THRESHOLD

def get_top_k() -> int:
    try:
        return int(os.getenv("TOP_K", str(DEFAULT_TOP_K)))
    except ValueError:
        return DEFAULT_TOP_K

def get_top_k_list() -> int:
    try:
        return int(os.getenv("TOP_K_LIST", str(DEFAULT_TOP_K_LIST)))
    except ValueError:
        return DEFAULT_TOP_K_LIST

def get_chunk_size() -> int:
    try:
        return int(os.getenv("CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)))
    except ValueError:
        return DEFAULT_CHUNK_SIZE

def get_chunk_overlap() -> int:
    try:
        return int(os.getenv("CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))
    except ValueError:
        return DEFAULT_CHUNK_OVERLAP

def get_num_ctx() -> int:
    try:
        return int(os.getenv("NUM_CTX", str(DEFAULT_NUM_CTX)))
    except ValueError:
        return DEFAULT_NUM_CTX

def get_num_predict() -> int:
    try:
        return int(os.getenv("NUM_PREDICT", str(DEFAULT_NUM_PREDICT)))
    except ValueError:
        return DEFAULT_NUM_PREDICT

def get_num_predict_list() -> int:
    try:
        return int(os.getenv("NUM_PREDICT_LIST", str(DEFAULT_NUM_PREDICT_LIST)))
    except ValueError:
        return DEFAULT_NUM_PREDICT_LIST

def get_temperature() -> float:
    try:
        return float(os.getenv("TEMPERATURE", str(DEFAULT_TEMPERATURE)))
    except ValueError:
        return DEFAULT_TEMPERATURE

def get_top_p() -> float:
    try:
        return float(os.getenv("TOP_P", str(DEFAULT_TOP_P)))
    except ValueError:
        return DEFAULT_TOP_P

def get_repeat_penalty() -> float:
    try:
        return float(os.getenv("REPEAT_PENALTY", str(DEFAULT_REPEAT_PENALTY)))
    except ValueError:
        return DEFAULT_REPEAT_PENALTY

def get_hybrid_vector_weight() -> float:
    try:
        return float(os.getenv("HYBRID_VECTOR_WEIGHT", str(DEFAULT_HYBRID_VECTOR_WEIGHT)))
    except ValueError:
        return DEFAULT_HYBRID_VECTOR_WEIGHT

def get_hybrid_keyword_weight() -> float:
    try:
        return float(os.getenv("HYBRID_KEYWORD_WEIGHT", str(DEFAULT_HYBRID_KEYWORD_WEIGHT)))
    except ValueError:
        return DEFAULT_HYBRID_KEYWORD_WEIGHT

def get_rerank_fetch_n() -> int:
    try:
        return int(os.getenv("RERANK_FETCH_N", str(DEFAULT_RERANK_FETCH_N)))
    except ValueError:
        return DEFAULT_RERANK_FETCH_N

def get_direct_fact_threshold() -> float:
    try:
        return float(os.getenv("DIRECT_FACT_SCORE_THRESHOLD", str(DEFAULT_DIRECT_FACT_SCORE_THRESHOLD)))
    except ValueError:
        return DEFAULT_DIRECT_FACT_SCORE_THRESHOLD

def get_keep_alive() -> str:
    return os.getenv("KEEP_ALIVE", DEFAULT_KEEP_ALIVE).strip() or DEFAULT_KEEP_ALIVE

def get_ollama_timeout() -> int:
    try:
        return int(os.getenv("OLLAMA_TIMEOUT", str(DEFAULT_OLLAMA_TIMEOUT)))
    except ValueError:
        return DEFAULT_OLLAMA_TIMEOUT

# ---------------------------------------------------------------------------
# Persistent ChromaDB Client & In-Memory Cache (Initialized ONCE at startup)
# ---------------------------------------------------------------------------
CHROMA_CLIENT = None
CHROMA_COLLECTION = None

def init_chroma():
    """Initializes ChromaDB persistent client and collection once at startup."""
    global CHROMA_CLIENT, CHROMA_COLLECTION
    if CHROMA_COLLECTION is not None:
        return CHROMA_COLLECTION
    try:
        import chromadb
        if CHROMA_CLIENT is None:
            CHROMA_CLIENT = chromadb.PersistentClient(path=CHROMA_PATH)
        CHROMA_COLLECTION = CHROMA_CLIENT.get_or_create_collection(
            name="rag_documents",
            metadata={"hnsw:space": "cosine"}
        )
        print("[ChromaDB] Initialized persistent ChromaDB client once at startup.")
        return CHROMA_COLLECTION
    except Exception as e:
        print(f"[ChromaDB Notice] Using unified document store: {e}")
        return None

# In-memory query cache: normalized question -> answer dictionary
_query_cache: dict[str, dict] = {}

def normalize_query(query: str) -> str:
    """Normalize text: lowercase, remove non-alphanumeric, collapse whitespace."""
    clean = re.sub(r"[^\w\s\u0B80-\u0BFF]", "", query.strip().lower())
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean

def get_cached_response(query: str, doc_key: str = "") -> dict | None:
    norm = normalize_query(query)
    key = f"{doc_key}::{norm}" if doc_key else norm
    if key in _query_cache:
        return dict(_query_cache[key])
    return None

def set_cached_response(query: str, response: dict, doc_key: str = ""):
    norm = normalize_query(query)
    if norm:
        key = f"{doc_key}::{norm}" if doc_key else norm
        if len(_query_cache) >= 500:
            first_key = next(iter(_query_cache))
            del _query_cache[first_key]
        _query_cache[key] = response

def clear_query_cache():
    global _query_cache
    _query_cache = {}

os.makedirs(CHROMA_PATH, exist_ok=True)
os.makedirs(UPLOADS_PATH, exist_ok=True)
init_chroma()


# ---------------------------------------------------------------------------
# Language & Style Detection (English, Tamil script, Thanglish)
# ---------------------------------------------------------------------------

THANGLISH_KEYWORDS = {
    # Pronouns & demonstratives
    "indha", "intha", "yindha", "yintha", "andha", "antha", "yandha", "endha", "entha", "yendha",
    "idhu", "ithu", "yidhu", "idha", "itha", "adhu", "athu", "adha", "atha", "edhu", "ethu",
    "idhula", "ithula", "adhula", "athula", "edhula", "ethula", "idhu-la", "adhu-la",
    "idhoda", "ithoda", "adhoda", "athoda", "idhuoda", "adhuoda",
    "nee", "neenga", "naan", "namma", "namakku", "enakku", "enaku", "unakku", "unaku",
    "unga", "ungalukku", "ungala", "avanga", "ivanga", "avan", "ival",
    # Question words & spelling variations
    "enna", "ena", "ennanu", "ennadhu", "enadhu",
    "edhuku", "edhukku", "ethuku", "ethukku", "yedhuku", "eduku",
    "epdi", "eppadi", "epadi", "yeppadi", "yepdi",
    "enga", "enge", "engu", "eppo", "eppodhu", "epothu", "yaar", "yaaru",
    "evlo", "evalo", "evvalavu", "evalavu", "ethana", "ethanai", "eththana",
    # Greetings, affirmations & closers
    "vanakkam", "vanakam", "vaazhthukkal", "nandri", "aama", "aamam", "seri", "sari", "seripa",
    "illa", "illai", "illana", "illaina", "illainu", "illanu",
    # Verbs & actions (including common spelling variations)
    "sollu", "solu", "solren", "solluren", "sollunga", "solunga", "solla", "solranga",
    "sollirukanga", "sollirukkaanga", "solirukanga", "sollirukku", "soliruku",
    "pannu", "panu", "panren", "pannuren", "pannanum", "pananum", "pandradhu", "pandrathu",
    "pannunga", "panunga", "panna", "pannalam", "panalam", "panniten", "pannuvom", "panni",
    "pannirukanga", "pannirukkaanga", "panirukanga", "pannirukku", "panniruku", "pottirukanga", "pottirukku",
    "irukku", "iruku", "irukka", "iruka", "irukkum", "irukum", "irundha", "iruntha", "irundhuchu",
    "irukinga", "irukkeenga", "irukkinga",
    "kidaikkum", "kidaikum", "kedaikkum", "kedaikum", "kidaikkala", "kidaikala", "kedaikala",
    "kidaikkuma", "kidaikuma", "kedaikuma",
    "theriyum", "theriyala", "theriyuma", "puriyala", "puriyudhu", "puriyum",
    "vaanga", "vanga", "vaangalam", "ponga", "varum", "varala", "varuma", "podu", "podanum",
    "kudunga", "kodunga", "anuppunga", "anupunga", "anupuvangala",
    "aagum", "agum", "aagala", "aagudhu", "aagiduchu", "aachu", "ayiduchu",
    "mudiyum", "mudiyuma", "mudiyadhu", "mudiyala", "venum", "venuma", "vendam", "vendaam",
    # Postpositions, particles, domain words & colloquial markers
    "oda", "kitta", "kita", "paththi", "pathi", "konjam", "romba", "mattum", "kooda",
    "vera", "verum", "ellam", "elam", "dhan", "thaan", "moolam", "nalla",
    "vilai", "vila", "theva", "thevai", "naal", "neram", "kadai", "porul", "porutkal",
    "thallubadi", "kulla", "kelunga", "paapom", "kelambren", "podhum", "poittu", "varata",
    "machan", "machi", "thala", "mudi", "ennai",
}

# Unambiguous lowercase postposition particles used in mixed Tanglish sentences
THANGLISH_PARTICLES = {"oda", "kku", "ku", "la", "le", "nu", "nnu", "lam"}

# Hyphenated mixed tokens like 'port-la', 'hair-oil-oda', 'safe-ah', 'ingredients-lam'
THANGLISH_HYPHEN_SUFFIX = re.compile(
    r"^(la|le|kku|ku|oda|ah|nu|nnu|lam|ngra|ngura|num|unga|ren|rom|radhu|rathu|dhu|chu|pa|nga)$",
    re.IGNORECASE,
)

# Distinctively Dravidian/Thanglish un-hyphenated word endings (avoid English endings like -le, -la, -ren, -pa)
THANGLISH_WORD_SUFFIXES = re.compile(
    r"^[a-z]{2,}(kku|oda|ngra|ngura|pannanum|pananum|irukanga|irukkaanga|irukku|iruku|"
    r"sollunga|solunga|pannunga|panunga|radhu|rathu|kidaikum|kidaikkum|lam)$",
    re.IGNORECASE,
)

ENGLISH_GRAMMAR_WORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "is", "are", "was", "were", "am", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "have", "has", "had", "the", "this", "that", "these", "those",
    "please", "tell", "explain", "describe", "list", "show", "give",
}

# Active session language memory to preserve style for short ambiguous follow-ups
_last_detected_style = "english"


def _detect_from_history(history: list[dict] | None) -> str | None:
    """Infer language style from the latest user turn in history (without mutating global state)."""
    if not isinstance(history, list) or not history:
        return None
    for turn in reversed(history):
        if not isinstance(turn, dict):
            continue
        if turn.get("role") == "user":
            if turn.get("lang") in ("english", "tamil", "thanglish"):
                return turn["lang"]
            prev_text = str(turn.get("content") or "").strip()
            if prev_text:
                return detect_language_style(prev_text, default="english", history=None, update_global=False)
    return None


def detect_language_style(
    text: str,
    default: str | None = None,
    history: list[dict] | None = None,
    update_global: bool = True,
) -> str:
    """
    Unified rule-based language & writing-style detector:
    - 'tamil': Tamil written in Tamil script (\u0B80-\u0BFF)
    - 'thanglish': Tamil written using English/Latin alphabet (including Tamil-English mix)
    - 'english': Standard English
    Preserves conversation style only for short ambiguous follow-up fragments without own markers.
    """
    global _last_detected_style
    hist_lang = _detect_from_history(history)
    fallback = default or hist_lang or _last_detected_style or "english"

    if not text or not text.strip():
        return fallback

    # 1. Any Tamil Unicode script -> strictly 'tamil'
    if re.search(r"[\u0B80-\u0BFF]", text):
        if update_global:
            _last_detected_style = "tamil"
        return "tamil"

    # 2. Tokenize Latin words (preserving original case for acronym checks like 'LA')
    orig_tokens = re.findall(r"[A-Za-z0-9-]+", text)
    if not orig_tokens:
        return fallback

    thanglish_score = 0
    english_grammar_hits = 0
    lower_tokens: list[str] = []

    for tok in orig_tokens:
        w = tok.lower()
        w_clean = re.sub(r"^[^a-z]+|[^a-z]+$", "", w)
        if not w_clean:
            continue
        lower_tokens.append(w_clean)

        if w_clean in ENGLISH_GRAMMAR_WORDS:
            english_grammar_hits += 1

        if w_clean in THANGLISH_KEYWORDS:
            thanglish_score += 2
            continue

        # Contextual particles ('la', 'ku', 'kku', 'nu', 'nnu', 'lam') when lowercase
        if w_clean in THANGLISH_PARTICLES and not tok.isupper() and tok != "La":
            if w_clean == "la" and re.search(r"\ba\s+la\b|\bla\s+la\b", text.lower()):
                continue
            thanglish_score += 2
            continue

        # Hyphenated mixed tokens like 'port-la', 'product-oda', 'safe-ah'
        if "-" in w:
            parts = [p for p in w.split("-") if p]
            if any(p in THANGLISH_KEYWORDS or THANGLISH_HYPHEN_SUFFIX.match(p) for p in parts):
                thanglish_score += 2
                continue

        # Distinctively Thanglish morphological suffixes (e.g. 'productslam', 'serverkku', 'pannanum')
        if len(w_clean) >= 5 and THANGLISH_WORD_SUFFIXES.match(w_clean):
            thanglish_score += 2

    # Question/emphasis particle 'ah' used in Thanglish (e.g. 'safe ah?', 'clear ah explain pannu')
    if re.search(r"\b[a-z]{2,}\s+ah(?:\?|$|\s+[a-z])", text.lower()) and not re.match(r"^\s*ah[,!\s]", text.lower()):
        thanglish_score += 2

    # Casual 'bro' combined with another indicator or non-English question phrasing
    if "bro" in lower_tokens and english_grammar_hits == 0 and len(lower_tokens) >= 2:
        # Check for missing English auxiliary verb (e.g. "price evlo bro?", "hair oil price bro?")
        if thanglish_score >= 1:
            thanglish_score += 1

    if thanglish_score >= 2:
        if update_global:
            _last_detected_style = "thanglish"
        return "thanglish"

    # Explicit English sentence/question structure never gets overridden by history
    if english_grammar_hits >= 1 or len(lower_tokens) >= 3:
        if update_global:
            _last_detected_style = "english"
        return "english"

    # Short ambiguous fragments (<= 2 words, e.g., 'price?', 'ingredients?', 'why?') preserve history style
    if len(lower_tokens) <= 2 and (default is None or hist_lang in ("tamil", "thanglish")):
        if hist_lang in ("tamil", "thanglish"):
            return hist_lang
        if default is None and history is None and _last_detected_style in ("tamil", "thanglish"):
            return _last_detected_style

    if update_global:
        _last_detected_style = "english"
    return "english"


# Legacy alias kept for compatibility — unified with detect_language_style
TANGLISH_INDICATOR_WORDS = THANGLISH_KEYWORDS


def detect_reply_language(text: str, history: list[dict] | None = None) -> str:
    """
    Unified language detection returning 'English', 'Tamil', or 'Tanglish'.
    Uses detect_language_style so all endpoints and prompts share one consistent detector.
    """
    style = detect_language_style(text, default=None, history=history, update_global=False)
    if style == "tamil":
        return "Tamil"
    if style == "thanglish":
        return "Tanglish"
    return "English"


def is_language_retry_enabled() -> bool:
    """Returns True if LANGUAGE_RETRY is enabled in environment (default True)."""
    val = os.getenv("LANGUAGE_RETRY", "true").strip().lower()
    return val in ("true", "1", "yes", "on")


# Thanglish spelling normalizer for retrieval (maps colloquial variants -> canonical token)
THANGLISH_SPELLING_MAP = {
    "eppadi": "epdi", "epadi": "epdi", "yeppadi": "epdi", "yepdi": "epdi",
    "ena": "enna", "ennanu": "enna", "ennadhu": "enna", "enadhu": "enna",
    "iruku": "irukku", "iruka": "irukku", "irukka": "irukku", "irukkum": "irukku", "irukum": "irukku",
    "evalo": "evlo", "evvalavu": "evlo", "evalavu": "evlo", "eththana": "ethana", "ethanai": "ethana",
    "ethuku": "edhuku", "ethukku": "edhuku", "edhukku": "edhuku", "yedhuku": "edhuku", "eduku": "edhuku",
    "pananum": "pannanum", "pandradhu": "pannanum", "pandrathu": "pannanum",
    "panunga": "pannunga", "panu": "pannu", "pannirukanga": "pannirukanga",
    "pannirukkaanga": "pannirukanga", "panirukanga": "pannirukanga",
    "solunga": "sollunga", "solu": "sollu", "sollirukanga": "sollirukanga",
    "sollirukkaanga": "sollirukanga", "solirukanga": "sollirukanga",
    "intha": "indha", "yindha": "indha", "antha": "andha", "entha": "endha",
    "ithu": "idhu", "athu": "adhu", "ethu": "edhu", "itha": "idha", "atha": "adha",
    "ithula": "idhula", "athula": "adhula", "vila": "vilai", "pathi": "paththi",
    "kedaikuma": "kidaikkum", "kidaikuma": "kidaikkum", "kidaikkuma": "kidaikkum",
    "kedaikkum": "kidaikkum", "kidaikum": "kidaikkum",
    "thevai": "theva", "agum": "aagum", "aagudhu": "aagum",
}


# Concept map for cross-lingual query expansion (Tamil/Thanglish -> English search terms)
CONCEPT_MAP = {
    # Price / Cost / Charges
    "evlo": ["price", "cost", "rate", "rs", "inr", "amount", "charge", "fee"],
    "vilai": ["price", "cost", "rate", "rs", "inr"],
    "panam": ["price", "cost", "payment", "money"],
    "kaasu": ["price", "cost", "payment", "money"],
    "விலை": ["price", "cost", "rate", "rs", "inr"],
    "கட்டணம்": ["charge", "fee", "price", "cost"],
    "மதிப்பு": ["price", "value", "cost"],
    "எவ்வளவு": ["price", "cost", "how much", "rate", "quantity"],
    # Ingredients / Contents / Composition
    "ingredients": ["ingredients", "contains", "made of", "composition", "contents", "formula"],
    "ingredient": ["ingredients", "contains", "made of", "composition", "contents"],
    "porul": ["ingredients", "product", "item", "material"],
    "porutkal": ["ingredients", "products", "items", "materials"],
    "pannirukanga": ["made with", "ingredients", "contains", "used", "added"],
    "pottirukanga": ["ingredients", "contains", "added", "made with"],
    "பொருட்கள்": ["ingredients", "products", "items", "contents"],
    "உள்ளடக்கம்": ["ingredients", "contents", "composition"],
    "பயன்படுத்தியிருக்காங்க": ["used", "ingredients", "contains", "made with"],
    "பயன்படுத்த": ["used", "use", "ingredients"],
    "சேர்க்கப்பட்ட": ["ingredients", "added", "contains"],
    # Purpose / What is it / Uses / Benefits
    "edhuku": ["purpose", "uses", "benefits", "what it does", "overview", "about", "features"],
    "use": ["use", "uses", "usage", "directions", "benefits", "purpose", "apply"],
    "aagum": ["used for", "benefits", "purpose", "cost", "takes"],
    "payan": ["use", "uses", "benefits", "purpose"],
    "nanmai": ["benefits", "advantages", "uses"],
    "பயன்": ["purpose", "use", "uses", "benefits", "features"],
    "பயன்படும்": ["purpose", "use", "uses", "benefits", "features"],
    "பயன்பாடு": ["purpose", "use", "usage", "benefits"],
    "பயன்கள்": ["uses", "benefits", "features"],
    "நன்மைகள்": ["benefits", "advantages"],
    "நோக்கம்": ["purpose", "objective", "about", "overview"],
    # How to use / Directions / Setup / Install / Run
    "epdi": ["how", "how to use", "directions", "steps", "usage", "apply", "instructions", "setup"],
    "pannanum": ["how to use", "steps", "directions", "instructions", "apply", "setup", "do"],
    "பயன்படுத்துவது": ["how to use", "usage", "directions", "steps", "apply"],
    "உபயோகிப்பது": ["how to use", "usage", "directions", "steps"],
    "எப்படி": ["how", "how to use", "steps", "directions", "usage", "setup"],
    "எவ்வாறு": ["how", "steps", "directions", "setup"],
    "install": ["install", "requirements", "setup", "pip"],
    "நிறுவுவது": ["install", "setup", "requirements", "pip"],
    "run": ["run", "start", "launch", "uvicorn", "server"],
    "இயங்குகிறது": ["run", "server", "start", "port"],
    "இயக்குவது": ["run", "start", "launch", "server"],
    "start": ["start", "run", "launch", "serve"],
    "தொடங்குவது": ["start", "run", "launch", "serve"],
    # Safety / Side effects / Warnings
    "safe": ["safe", "safety", "side effects", "natural", "warning", "caution", "tested"],
    "baadhippu": ["side effects", "harm", "warning", "safety"],
    "பாதுகாப்பு": ["safe", "safety", "protection"],
    "பாதுகாப்பானதா": ["safe", "safety", "side effects"],
    "பக்க": ["side effects"],
    # Delivery / Shipping / Timing / Location / Offers / Return
    "delivery": ["delivery", "shipping", "dispatch", "courier", "charge", "fee", "days"],
    "anupuvangala": ["delivery", "shipping", "dispatch"],
    "டெலிவரி": ["delivery", "shipping", "charge", "days"],
    "neram": ["timing", "hours", "open", "close", "schedule"],
    "நேரம்": ["timing", "hours", "open", "close"],
    "kadai": ["shop", "store", "address", "location"],
    "முகவரி": ["address", "location"],
    "thallubadi": ["discount", "offer", "promo"],
    "தள்ளுபடி": ["discount", "offer"],
    "சலுகை": ["offer", "discount", "deal"],
    # Document / Summary / Explain / Products
    "sollirukanga": ["summary", "overview", "details", "about", "described"],
    "explain": ["explain", "overview", "summary", "details", "description"],
    "products": ["products", "items", "catalog", "list", "offerings"],
    "product": ["product", "item", "details", "name"],
    "vera": ["other", "more", "else", "additional", "products"],
    "தகவல்": ["information", "details", "about", "summary"],
    # Common Tamil transliterations of product terms
    "ஹேர்": ["hair"],
    "ஆயில்": ["oil"],
    "ஆயிலின்": ["oil"],
    "எண்ணெய்": ["oil", "hair oil"],
    "கூந்தல்": ["hair"],
    "முடி": ["hair"],
    "சோப்பு": ["soap"],
    # Port / Host / Server / Network / Architecture / Errors (kept for project documentation)
    "port": ["port", "host", "localhost", "8000"],
    "போர்ட்": ["port", "host", "localhost", "8000"],
    "server": ["server", "uvicorn", "fastapi", "host"],
    "சேவையகம்": ["server", "uvicorn", "fastapi", "host"],
    "theva": ["requirements", "prerequisites", "dependencies"],
    "தேவை": ["requirements", "prerequisites", "dependencies"],
    "model": ["model", "slm", "llm", "ollama"],
    "மாதிரி": ["model", "slm", "llm", "ollama"],
    "stack": ["stack", "backend", "frontend", "docker"],
    "error": ["error", "fix", "troubleshooting", "failed"],
    "பிழை": ["error", "fix", "troubleshooting", "failed"],
    "பிரச்சனை": ["error", "problem", "fix"],
}

# Pure grammatical / filler Thanglish & Tamil words stripped when forming the English search query
_GRAMMAR_FILLER_TOKENS = {
    "indha", "andha", "endha", "idhu", "adhu", "edhu", "idha", "adha", "idhula", "adhula",
    "idhoda", "adhoda", "nee", "neenga", "naan", "namma", "unga", "enakku", "unakku",
    "enna", "irukku", "la", "le", "ku", "kku", "oda", "ah", "nu", "nnu", "lam",
    "konjam", "romba", "mattum", "kooda", "bro", "pa", "nga", "dhan", "thaan",
    "paththi", "pathi", "sollu", "sollunga", "pannu", "pannunga", "add", "clear",
    "இந்த", "அந்த", "எந்த", "இது", "அது", "எது", "இதில்", "அதில்", "என்ன",
    "உள்ள", "உள்ளது", "இருக்கிறது", "பற்றி", "கொஞ்சம்", "சொல்லுங்கள்",
}


def clean_mixed_token(token: str) -> list[str]:
    """Extract root words from mixed Tamil-English or Thanglish suffixed tokens."""
    results = [token]
    # Strip Tamil case endings attached to English words (e.g., 'port-ல்' -> 'port', 'product-ல்' -> 'product')
    tamil_stripped = re.sub(r"[-–—]*[\u0B80-\u0BFF]+$", "", token).strip("-–—")
    if tamil_stripped and tamil_stripped != token:
        results.append(tamil_stripped)

    # Strip Tamil case suffixes on Tamil words (e.g., 'ஆயிலின்' -> 'ஆயில்')
    if re.search(r"[\u0B80-\u0BFF]", token):
        ta_stem = re.sub(r"(இன்|உக்கு|க்கு|ஐ|இல்|ல்|ஆல்|உடன்|கள்)$", "", token)
        if ta_stem and len(ta_stem) >= 2 and ta_stem != token:
            results.append(ta_stem)

    # Do not stem known whole Thanglish words (like 'irukku', 'sollu') into fragments ('iru', 'sol')
    if token.lower() in THANGLISH_KEYWORDS or normalize_thanglish_token(token) in THANGLISH_KEYWORDS:
        return results

    # Strip hyphenated Thanglish postpositions (e.g., 'port-la' -> 'port', 'oil-oda' -> 'oil')
    if "-" in token:
        hyph_stripped = re.sub(
            r"[-–—]+(la|le|kku|ku|oda|ah|nu|nnu|lam|ngra|num|unga|ren|radhu|rathu)$",
            "",
            token,
            flags=re.IGNORECASE,
        )
        if hyph_stripped and len(hyph_stripped) >= 3 and hyph_stripped != token:
            results.append(hyph_stripped)
    else:
        # Un-hyphenated: only strip distinctively Dravidian suffixes (avoid English -le/-la)
        thang_stripped = re.sub(
            r"(kku|oda|ngra|lam|radhu|rathu)$",
            "",
            token,
            flags=re.IGNORECASE,
        )
        if thang_stripped and len(thang_stripped) >= 3 and thang_stripped != token:
            results.append(thang_stripped)

    return results


def normalize_thanglish_token(token: str) -> str:
    """Normalize common Thanglish spelling variations to canonical forms."""
    t = token.lower().strip()
    return THANGLISH_SPELLING_MAP.get(t, t)


def build_english_search_query(query: str) -> str:
    """
    Normalize Thanglish spelling and expand Tamil/Thanglish concepts into an English search query
    for cross-lingual retrieval (while preserving the original query separately for Gemma).
    """
    raw_tokens = re.findall(r"[\w\u0B80-\u0BFF-]+", (query or "").lower())
    english_terms: list[str] = []
    seen: set[str] = set()

    def add_term(term: str):
        for part in term.split():
            p = part.strip("-").strip().lower()
            if p and p not in seen:
                seen.add(p)
                english_terms.append(p)

    for raw_tok in raw_tokens:
        candidates = clean_mixed_token(raw_tok)
        matched_concept = False
        raw_is_thanglish = (raw_tok in THANGLISH_KEYWORDS) or (normalize_thanglish_token(raw_tok) in THANGLISH_KEYWORDS)
        for cand in candidates:
            norm_cand = normalize_thanglish_token(cand)
            if cand in CONCEPT_MAP:
                for mapped in CONCEPT_MAP[cand][:4]:
                    add_term(mapped)
                matched_concept = True
            if norm_cand in CONCEPT_MAP:
                for mapped in CONCEPT_MAP[norm_cand][:4]:
                    add_term(mapped)
                matched_concept = True
            # Keep ASCII content words that aren't pure Thanglish grammar fillers or Thanglish verb stems
            if re.fullmatch(r"[a-z0-9-]+", norm_cand):
                if norm_cand not in _GRAMMAR_FILLER_TOKENS and norm_cand not in STOPWORDS:
                    if not raw_is_thanglish and norm_cand not in THANGLISH_KEYWORDS and not matched_concept:
                        add_term(norm_cand)
                    elif matched_concept and cand == raw_tok and norm_cand not in THANGLISH_KEYWORDS and norm_cand not in CONCEPT_MAP:
                        add_term(norm_cand)

    return " ".join(english_terms).strip()


def expand_query_terms(query: str, history: list[dict] | None = None) -> list[str]:
    """Tokenize and expand query terms using spelling normalization, concept mapping, and optional history."""
    raw_tokens = re.findall(r"[\w\u0B80-\u0BFF-]+", (query or "").lower())
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(t: str):
        if t and t not in seen:
            seen.add(t)
            expanded.append(t)

    for t in raw_tokens:
        _add(t)
        norm_t = normalize_thanglish_token(t)
        _add(norm_t)
        for cleaned in clean_mixed_token(t):
            _add(cleaned)
            norm_c = normalize_thanglish_token(cleaned)
            _add(norm_c)
            for key in (cleaned, norm_c):
                if key in CONCEPT_MAP:
                    for mapped in CONCEPT_MAP[key]:
                        for word in mapped.split():
                            _add(word)
        for key in (t, norm_t):
            if key in CONCEPT_MAP:
                for mapped in CONCEPT_MAP[key]:
                    for word in mapped.split():
                        _add(word)

    # Augment follow-up terms from immediate previous turn if query is concise
    if history and len(raw_tokens) <= 5:
        for turn in reversed(history[-2:]):
            prev_content = turn.get("content", "")
            prev_words = re.findall(r"[a-zA-Z0-9]+", prev_content.lower())
            for pw in prev_words:
                if len(pw) >= 4 and pw not in ["this", "that", "what", "where", "have", "with", "from", "price", "about"]:
                    _add(pw)

    return expanded


STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "and", "or", "but", "it", "its", "this", "that", "these", "those"
}

# ---------------------------------------------------------------------------
# IMPROVEMENT 1: Query Cleanup (fuzzy typo-fix + filler-word drop)
# ---------------------------------------------------------------------------

# Filler words to drop from the retrieval query (not from the user-visible question)
_FILLER_WORDS = {
    "please", "pls", "plz", "kindly", "tell", "me", "give", "show", "need", "want",
    "know", "about", "can", "you", "do", "have", "what", "which", "how", "when",
    "where", "is", "are", "the", "a", "an", "my", "our", "your", "their",
    # Tanglish fillers
    "sollu", "sollunga", "pannunga", "panunga", "kelunga", "vaanga", "ponga",
    "konjam", "romba", "ennaku", "enaku", "unga", "neenga", "naan",
    "enga", "enge", "epdi", "eppadi", "enna", "edhu", "ethu", "idhu", "adhu",
    "la", "le", "ku", "kku", "oda", "pathi", "paththi",
}

# Global vocabulary built from indexed chunks (populated at index time and on each search)
_DOC_VOCABULARY: set[str] = set()


def _build_vocabulary(chunks) -> set[str]:
    """Extract all word tokens from indexed chunks for fuzzy correction."""
    vocab: set[str] = set()
    for c in chunks:
        for tok in re.findall(r"[a-zA-Z0-9]+", (c.text or "").lower()):
            if len(tok) >= 3:
                vocab.add(tok)
    return vocab


def _fuzzy_fix_word(word: str, vocab: set[str], cutoff: float = 0.82) -> str:
    """Return the closest vocabulary word if it is clearly better; else return the original."""
    if not vocab or len(word) < 4 or word in vocab:
        return word
    matches = difflib.get_close_matches(word, vocab, n=1, cutoff=cutoff)
    return matches[0] if matches else word


def cleanup_retrieval_query(raw_query: str) -> str:
    """
    Clean the query for retrieval ONLY (the original question is still shown to the model).
    Steps:
    1. Lowercase.
    2. Drop filler words.
    3. Fuzzy-fix remaining words against the document vocabulary.
    Returns the cleaned token string.
    """
    tokens = re.findall(r"[a-zA-Z0-9\u0B80-\u0BFF]+", raw_query.lower())
    kept = [t for t in tokens if t not in _FILLER_WORDS and len(t) >= 2]
    if not kept:
        kept = tokens  # fall back to all tokens if everything was a filler

    # Fuzzy-fix only Latin words (skip Tamil script tokens)
    vocab = _DOC_VOCABULARY
    fixed = []
    for tok in kept:
        if re.search(r"[\u0B80-\u0BFF]", tok):
            fixed.append(tok)
        else:
            fixed.append(_fuzzy_fix_word(tok, vocab))

    return " ".join(fixed) if fixed else raw_query.lower()


# ---------------------------------------------------------------------------
# IMPROVEMENT 5: Clarification intent – "how much?" with no item named
# ---------------------------------------------------------------------------

# Generic price-intent patterns (language-neutral)
_PRICE_ONLY_PATTERNS = [
    r"^(how much|evalo|evvalavu|vilai|rate|cost|price)\s*[\?\.\!]?$",
    r"^(enna price|enna vilai|enna rate|what is the price|what.s the price)\s*[\?\.\!]?$",
]
_TIMING_ONLY_PATTERNS = [
    r"^(timings?|hours?|open|close|neram|thirappu|moodum)\s*[\?\.\!]?$",
    r"^(what (are|is) (the )?(timings?|hours?))\s*[\?\.\!]?$",
]

def _is_bare_price_question(query: str) -> bool:
    q = query.strip().lower()
    return any(re.match(p, q) for p in _PRICE_ONLY_PATTERNS)

def _is_bare_timing_question(query: str) -> bool:
    q = query.strip().lower()
    return any(re.match(p, q) for p in _TIMING_ONLY_PATTERNS)

def get_clarification_question(query: str, lang: str) -> str | None:
    """
    If the question is a bare price/timing question with no item name, return a
    clarifying question in the customer's language. Returns None otherwise.
    """
    q = query.strip()
    # Check if there is any topic (item/noun) besides the price/timing keyword
    topic_tokens = DocumentStore._extract_topic_tokens(q)
    if topic_tokens:
        return None  # has a specific item – no clarification needed

    if _is_bare_price_question(q):
        if lang == "Tamil":
            return "எந்த பொருளின் விலை தேவை?"
        elif lang in ("Tanglish", "thanglish"):
            return "Edhu pathi price kekkuringa? Item sollunga."
        return "Which item are you asking about?"

    if _is_bare_timing_question(q):
        if lang == "Tamil":
            return "எந்த நேரம் அல்லது சேவை பற்றி கேட்கிறீர்கள்?"
        elif lang in ("Tanglish", "thanglish"):
            return "Edhu pathi timing kekkuringa? Konjam specify pannunga."
        return "Which service or store timing did you want to know?"

    return None


# ---------------------------------------------------------------------------
# Document Storage and Retrieval (ChromaDB compatible + BM25 indexing)
# ---------------------------------------------------------------------------

class DocChunk:
    """Represents a chunk of text with source, page metadata, and optional dense embedding."""
    def __init__(self, text: str, source: str, page: int = 0, embedding: list[float] | None = None):
        self.text = text.strip()
        self.source = os.path.basename(source)
        self.page = int(page) if page is not None and isinstance(page, (int, float)) else 0
        self.embedding = embedding

    def to_dict(self):
        d = {"text": self.text, "source": self.source, "page": self.page}
        if self.embedding is not None:
            d["embedding"] = self.embedding
        return d

    @classmethod
    def from_dict(cls, data):
        return cls(
            text=data.get("text", ""),
            source=data.get("source", "unknown"),
            page=data.get("page", 0),
            embedding=data.get("embedding")
        )


def generate_embeddings(texts: list[str]) -> tuple[list[list[float]] | None, str | None]:
    """
    Generate dense embeddings using the configured Ollama embedding model via /api/embed.
    Returns (list_of_embeddings, error_message).
    """
    if not texts:
        return [], None

    model = get_embedding_model_name()
    if not model:
        return None, "EMBEDDING_MODEL_NAME is not configured in .env"
    base_url = get_ollama_base_url()
    status = check_ollama_status()
    if not status["online"]:
        return None, f"Cannot connect to Ollama at {base_url} ({status.get('error', 'offline')})"

    try:
        url = f"{base_url}/api/embed"
        payload = {
            "model": model,
            "input": texts,
            "keep_alive": get_keep_alive()
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "RAG-Chatbot"}
        )
        with urllib.request.urlopen(req, timeout=get_ollama_timeout()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            embs = data.get("embeddings", [])
            if embs and len(embs) == len(texts):
                return embs, None
            return None, f"Embedding model '{model}' returned unexpected response structure."
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        return None, f"Ollama HTTP error {e.code} while embedding with '{model}': {body[:250]}"
    except Exception as e:
        return None, f"Failed to generate embeddings with '{model}': {str(e)}"


class DocumentStore:
    """
    Persistent ChromaDB-backed vector store with JSON metadata mirror and BM25 hybrid search.
    Uses the configured Ollama embedding model (embeddinggemma-2) for both chunks and queries.
    """
    def __init__(self):
        self.chunks: list[DocChunk] = []
        self.file_registry = {}  # {filename: chunk_count}
        self.last_uploaded_doc: str | None = None
        self.load()

    def load(self):
        self.chunks = []
        self.file_registry = {}
        self.last_uploaded_doc = None
        if os.path.exists(STORE_FILE):
            try:
                with open(STORE_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.chunks = [DocChunk.from_dict(c) for c in data.get("chunks", [])]
                    self.file_registry = data.get("file_registry", {})
                    last_doc = data.get("last_uploaded_doc")
                    if last_doc and last_doc in self.file_registry:
                        self.last_uploaded_doc = last_doc
                    elif self.file_registry:
                        self.last_uploaded_doc = list(self.file_registry.keys())[-1]
                # Rebuild vocabulary after loading
                global _DOC_VOCABULARY
                _DOC_VOCABULARY = _build_vocabulary(self.chunks)
            except Exception as e:
                print(f"[Store] Warning: Could not load existing store: {e}")

        # Sync existing persisted store <-> ChromaDB on startup
        col = init_chroma()
        if col is not None:
            try:
                chroma_count = col.count()
                if chroma_count == 0 and any(c.embedding for c in self.chunks):
                    by_src: dict[str, list[DocChunk]] = {}
                    for c in self.chunks:
                        if c.embedding:
                            by_src.setdefault(c.source, []).append(c)
                    for src, src_chunks in by_src.items():
                        self._sync_chunks_to_chroma(src, src_chunks, replace_existing=False)
                elif chroma_count > 0 and not self.chunks:
                    got = col.get(include=["documents", "metadatas", "embeddings"])
                    docs = got.get("documents") or []
                    metas = got.get("metadatas") or []
                    embs = got.get("embeddings") or []
                    for i, doc_text in enumerate(docs):
                        meta = metas[i] if i < len(metas) and metas[i] else {}
                        emb = list(embs[i]) if i < len(embs) and embs[i] is not None else None
                        src = str(meta.get("source", "unknown"))
                        pg = int(meta.get("page", 0))
                        self.chunks.append(DocChunk(text=doc_text, source=src, page=pg, embedding=emb))
                        self.file_registry[src] = self.file_registry.get(src, 0) + 1
                    if self.file_registry:
                        self.last_uploaded_doc = list(self.file_registry.keys())[-1]
                        self.save()
            except Exception as e:
                print(f"[ChromaDB] Startup sync notice: {e}")

    def save(self):
        try:
            os.makedirs(CHROMA_PATH, exist_ok=True)
            with open(STORE_FILE, "w", encoding="utf-8") as f:
                json.dump({
                    "chunks": [c.to_dict() for c in self.chunks],
                    "file_registry": self.file_registry,
                    "last_uploaded_doc": self.last_uploaded_doc
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[Store] Warning: Could not save store: {e}")

    def _sync_chunks_to_chroma(self, clean_name: str, chunks: list[DocChunk], replace_existing: bool = True) -> int:
        """Persist embedded chunks into ChromaDB and verify they are stored."""
        col = init_chroma()
        if col is None:
            return 0

        if replace_existing:
            existing = col.get()
            if existing and existing.get("ids"):
                col.delete(ids=existing["ids"])
        else:
            try:
                col.delete(where={"source": clean_name})
            except Exception:
                pass

        embedded_pairs = [(idx, c) for idx, c in enumerate(chunks) if c.embedding and len(c.embedding) > 0]
        if not embedded_pairs:
            return 0

        ids = [f"{clean_name}::chunk_{idx}" for idx, _ in embedded_pairs]
        documents = [c.text for _, c in embedded_pairs]
        metadatas = [{"source": clean_name, "page": int(c.page), "chunk_index": int(idx)} for idx, c in embedded_pairs]
        embeddings = [[float(x) for x in c.embedding] for _, c in embedded_pairs]

        col.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

        # Verify ChromaDB actually contains the uploaded document's chunks
        verified = col.get(where={"source": clean_name})
        verified_count = len(verified.get("ids", [])) if verified else 0
        if verified_count != len(embedded_pairs):
            raise RuntimeError(
                f"ChromaDB verification failed for '{clean_name}': expected {len(embedded_pairs)} chunks, found {verified_count}."
            )
        print(f"[ChromaDB] Verified {verified_count} chunks stored for '{clean_name}' (total in collection: {col.count()}).", flush=True)
        return verified_count

    def verify_document_indexed(self, filename: str | None = None) -> tuple[bool, int]:
        """
        Verify that chunks for the given document exist in ChromaDB (or in-memory store for embeddingless tests).
        """
        clean_name = os.path.basename(filename) if filename else None
        col = init_chroma()
        if col is not None:
            try:
                if clean_name:
                    got = col.get(where={"source": clean_name})
                    cnt = len(got.get("ids", [])) if got else 0
                    if cnt > 0:
                        return True, cnt
                    # Allow in-memory store chunks created directly by unit tests without Chroma embeddings
                    mem_chunks = [c for c in self.chunks if c.source == clean_name]
                    if mem_chunks and all(not c.embedding for c in mem_chunks):
                        return True, len(mem_chunks)
                    return False, 0
                total = col.count()
                if total > 0:
                    return True, total
            except Exception as e:
                print(f"[ChromaDB] Verification notice: {e}")

        if clean_name:
            mem_cnt = sum(1 for c in self.chunks if c.source == clean_name)
            return mem_cnt > 0, mem_cnt
        return len(self.chunks) > 0, len(self.chunks)

    def add_chunks(self, filename: str, new_chunks: list[DocChunk], replace_existing: bool = True, strict_chroma: bool = False):
        clean_name = os.path.basename(filename)
        if replace_existing:
            self.chunks = []
            self.file_registry = {}
            if os.path.exists(UPLOADS_PATH):
                for existing_file in os.listdir(UPLOADS_PATH):
                    if existing_file != clean_name:
                        old_path = os.path.join(UPLOADS_PATH, existing_file)
                        try:
                            if os.path.isfile(old_path):
                                os.remove(old_path)
                        except OSError:
                            pass
        else:
            self.chunks = [c for c in self.chunks if c.source != clean_name]

        # Sync to ChromaDB if embeddings are present
        if any(c.embedding and len(c.embedding) > 0 for c in new_chunks):
            try:
                self._sync_chunks_to_chroma(clean_name, new_chunks, replace_existing=replace_existing)
            except Exception as e:
                if strict_chroma:
                    raise
                print(f"[ChromaDB Notice] Sync warning for '{clean_name}': {e}")
        elif replace_existing:
            col = init_chroma()
            if col is not None:
                try:
                    existing = col.get()
                    if existing and existing.get("ids"):
                        col.delete(ids=existing["ids"])
                except Exception:
                    pass

        self.chunks.extend(new_chunks)
        self.file_registry[clean_name] = len(new_chunks)
        self.last_uploaded_doc = clean_name
        # Rebuild vocabulary for fuzzy query correction
        global _DOC_VOCABULARY
        _DOC_VOCABULARY = _build_vocabulary(self.chunks)
        self.save()

    def clear(self):
        self.chunks = []
        self.file_registry = {}
        self.last_uploaded_doc = None
        col = init_chroma()
        if col is not None:
            try:
                existing = col.get()
                if existing and existing.get("ids"):
                    col.delete(ids=existing["ids"])
            except Exception as e:
                print(f"[ChromaDB] Clear warning: {e}")
        if os.path.exists(STORE_FILE):
            try:
                os.remove(STORE_FILE)
            except Exception:
                pass

    def count(self):
        return len(self.chunks)

    def get_files(self):
        return [{"filename": fn, "chunks": count} for fn, count in self.file_registry.items()]

    def vector_search(
        self,
        query_embedding: list[float],
        k: int = 4,
        threshold: float = 0.30,
        source_filter: str | None = None,
        return_scores: bool = False,
    ):
        """
        Cosine similarity search using vector embeddings (from EmbeddingGemma 2).
        Supports isolating document context by source_filter.
        """
        try:
            candidates = self.chunks
            if source_filter:
                candidates = [c for c in candidates if c.source == source_filter]

            valid = [c for c in candidates if c.embedding and len(c.embedding) > 0]
            if not valid:
                return [], 0.0, None

            if HAS_NUMPY:
                q_vec = np.array(query_embedding, dtype=np.float32)
                q_norm = float(np.linalg.norm(q_vec))
                if q_norm == 0:
                    return [], 0.0, None

                c_matrix = np.array([c.embedding for c in valid], dtype=np.float32)
                c_norms = np.linalg.norm(c_matrix, axis=1)
                c_norms[c_norms == 0] = 1e-9

                sims = np.dot(c_matrix, q_vec) / (c_norms * q_norm)
                scored = sorted(zip(sims, valid), key=lambda x: x[0], reverse=True)
            else:
                # Fast pure-Python cosine similarity fallback (no compiled C-extensions required)
                q_norm_sq = sum(x * x for x in query_embedding)
                if q_norm_sq <= 0:
                    return [], 0.0, None
                q_norm = math.sqrt(q_norm_sq)

                scored = []
                for c in valid:
                    emb = c.embedding
                    c_norm_sq = sum(y * y for y in emb)
                    if c_norm_sq <= 0:
                        sim = 0.0
                    else:
                        c_norm = math.sqrt(c_norm_sq)
                        dot = sum(x * y for x, y in zip(query_embedding, emb))
                        sim = dot / (c_norm * q_norm)
                    scored.append((sim, c))

                scored.sort(key=lambda x: x[0], reverse=True)

            best_score = float(scored[0][0]) if scored else 0.0
            relevant_pairs = [(chunk, float(score)) for score, chunk in scored if score >= threshold][:k]
            if return_scores:
                return relevant_pairs, best_score, None
            log_pairs = relevant_pairs if relevant_pairs else [(chunk, float(score)) for score, chunk in scored[:min(2, len(scored))]]
            for chunk, sc in log_pairs:
                print(f"[Retrieval] Chunk: {chunk.source} (page {chunk.page + 1}) | similarity={sc:.4f}", flush=True)
            relevant = [chunk for chunk, _ in relevant_pairs]
            return relevant, best_score, None
        except Exception as e:
            return [], 0.0, f"Vector search error: {str(e)}"

    def similarity_search(self, query: str, k: int = 4, threshold: float = 0.2, history: list[dict] | None = None, source_filter: str | None = None):
        """Multilingual similarity search with relevance thresholding."""
        chunks, best_score, err = self.search_with_status(query, k=k, threshold=threshold, history=history, source_filter=source_filter)
        if err:
            raise RuntimeError(err)
        return chunks

    _GENERIC_TOPIC_STOPWORDS = {
        "what", "when", "where", "which", "who", "whom", "how", "why", "is", "are", "was", "were",
        "do", "does", "did", "can", "could", "will", "would", "should", "have", "has", "had",
        "you", "your", "yours", "we", "our", "they", "their", "this", "that", "these", "those",
        "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "at", "by", "with", "from",
        "about", "tell", "me", "give", "show", "any", "some", "please", "pls", "explain", "clear",
        "use", "used", "using", "uses", "apply", "add", "added", "made", "contains",
        "product", "products", "item", "items", "document", "documents", "doc", "pdf", "file",
        "price", "prices", "rate", "rates", "cost", "costs", "charge", "charges", "fee", "fees",
        "detail", "details", "info", "information", "available", "availability", "stock",
        "enna", "ena", "evlo", "evalo", "evvalavu", "ethana", "irukku", "iruku", "irukka", "iruka", "irukkum",
        "unga", "ungala", "ungalukku", "kita", "kitta", "ta", "la", "le", "ku", "kku", "oda", "ah", "nu",
        "pathi", "paththi", "sollu", "solu", "sollunga", "solunga", "sollirukanga", "sollirukkaanga",
        "pannu", "panu", "pannunga", "panunga", "pannanum", "pananum", "pannirukanga", "pannirukkaanga",
        "vaanga", "vaangalam", "kedaikuma", "kidaikkuma", "kidaikuma", "aagum", "agum", "aagudhu",
        "venum", "eppadi", "epdi", "epadi", "eppo", "enga", "edhu", "ethu", "idhu", "ithu", "idha", "itha",
        "adhu", "athu", "adha", "atha", "idhula", "ithula", "adhula", "athula", "indha", "intha",
        "lam", "ellam", "konjam", "romba", "vera", "bro", "pa", "nga",
    }

    @classmethod
    def _extract_topic_tokens(cls, query: str) -> list[str]:
        tokens = re.findall(r"[a-zA-Z0-9]+", (query or "").lower())
        topic = []
        for t in tokens:
            norm_t = normalize_thanglish_token(t)
            if len(norm_t) < 3 or norm_t in cls._GENERIC_TOPIC_STOPWORDS or t in cls._GENERIC_TOPIC_STOPWORDS:
                continue
            topic.append(norm_t)
        return topic

    @staticmethod
    def _chunk_keyword_hits(chunk_text: str, topic_tokens: list[str]) -> int:
        text_low = (chunk_text or "").lower()
        hits = 0
        for tok in topic_tokens:
            stem = tok[:5] if len(tok) >= 6 else tok
            if re.search(rf"\b{re.escape(tok)}\b", text_low) or (
                len(stem) >= 4 and re.search(rf"\b{re.escape(stem)}", text_low)
            ):
                hits += 1
        return hits

    @classmethod
    def _chunk_rerank_score(cls, chunk_text: str, query: str, topic_tokens: list[str]) -> tuple[int, int, int]:
        text_low = (chunk_text or "").lower()
        distinct_hits = cls._chunk_keyword_hits(text_low, topic_tokens)
        phrase_hits = 0
        if len(topic_tokens) >= 2:
            for i in range(len(topic_tokens) - 1):
                big = f"{topic_tokens[i]} {topic_tokens[i + 1]}"
                if re.search(rf"\b{re.escape(big)}", text_low):
                    phrase_hits += 1
        is_row = 1 if ("product:" in text_low or "columns:" in text_low or "section:" in text_low) else 0
        return (distinct_hits + phrase_hits * 2, phrase_hits, is_row)

    def _compute_bm25_scores(
        self,
        target_chunks: list[DocChunk],
        query: str,
        history: list[dict] | None = None,
    ) -> list[tuple[float, DocChunk]]:
        """Compute BM25 lexical relevance scores using cross-lingually expanded query terms."""
        if not target_chunks:
            return []
        query_tokens = expand_query_terms(query, history=history)
        meaningful_query_tokens = [t for t in query_tokens if t not in STOPWORDS and len(t) > 1]
        if not meaningful_query_tokens:
            meaningful_query_tokens = query_tokens
        if not meaningful_query_tokens:
            return [(1.0, c) for c in target_chunks]

        def doc_tokenize(text: str):
            return re.findall(r"[\w\u0B80-\u0BFF-]+", text.lower())

        doc_tokens_list = [doc_tokenize(c.text) for c in target_chunks]
        num_docs = len(target_chunks)
        avg_doc_len = sum(len(d) for d in doc_tokens_list) / max(1, num_docs)

        df: dict[str, int] = {}
        for d in doc_tokens_list:
            for t in set(d):
                df[t] = df.get(t, 0) + 1

        k1 = 1.5
        b = 0.75
        scores: list[tuple[float, DocChunk]] = []
        q_clean = (query or "").lower().strip()

        for i, d in enumerate(doc_tokens_list):
            doc_len = len(d)
            score = 0.0
            term_counts: dict[str, int] = {}
            for t in d:
                term_counts[t] = term_counts.get(t, 0) + 1

            matched_meaningful = 0
            for qt in meaningful_query_tokens:
                if qt in term_counts:
                    matched_meaningful += 1
                    freq = term_counts[qt]
                    idf = math.log(1 + (num_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
                    idf = max(idf, 0.25)
                    denom = freq + k1 * (1 - b + b * (doc_len / max(1.0, avg_doc_len)))
                    score += idf * ((freq * (k1 + 1)) / max(0.001, denom))

            c_lower = target_chunks[i].text.lower()
            if len(q_clean) > 3 and q_clean in c_lower:
                score += 5.0
                matched_meaningful += 1

            if matched_meaningful == 0:
                score = 0.0
            scores.append((score, target_chunks[i]))

        scores.sort(key=lambda x: x[0], reverse=True)
        return scores

    def _chroma_vector_search(
        self,
        query_embeddings: list[list[float]],
        k: int,
        source_filter: str | None = None,
    ) -> dict[tuple[str, int, str], tuple[DocChunk, float]] | None:
        """
        Query persistent ChromaDB collection across one or more query embeddings
        (original + English-expanded query) and deduplicate keeping max cosine similarity.
        Returns None if ChromaDB cannot be queried or has no matching documents.
        """
        col = init_chroma()
        if col is None:
            return None
        try:
            where_clause = {"source": source_filter} if source_filter else None
            if where_clause:
                existing = col.get(where=where_clause)
                avail = len(existing.get("ids", [])) if existing else 0
            else:
                avail = col.count()
            if avail <= 0:
                return None

            n_res = min(max(k * 4, 8), avail)
            res = col.query(
                query_embeddings=[[float(x) for x in emb] for emb in query_embeddings],
                n_results=n_res,
                where=where_clause,
                include=["documents", "metadatas", "distances"],
            )
            docs_lists = res.get("documents") or []
            metas_lists = res.get("metadatas") or []
            dists_lists = res.get("distances") or []

            merged: dict[tuple[str, int, str], tuple[DocChunk, float]] = {}
            for q_idx in range(len(docs_lists)):
                q_docs = docs_lists[q_idx] or []
                q_metas = metas_lists[q_idx] if q_idx < len(metas_lists) else []
                q_dists = dists_lists[q_idx] if q_idx < len(dists_lists) else []
                for j, doc_text in enumerate(q_docs):
                    meta = q_metas[j] if j < len(q_metas) and q_metas[j] else {}
                    dist = float(q_dists[j]) if j < len(q_dists) and q_dists[j] is not None else 1.0
                    sim = max(0.0, 1.0 - dist)
                    src = str(meta.get("source", source_filter or "unknown"))
                    pg = int(meta.get("page", 0))
                    key = (src, pg, doc_text.strip())
                    if key not in merged or sim > merged[key][1]:
                        merged[key] = (DocChunk(text=doc_text, source=src, page=pg), sim)
            return merged
        except Exception as e:
            print(f"[ChromaDB Query Notice] {e}")
            return None

    def search_with_status(
        self,
        query: str,
        k: int = 4,
        threshold: float = 0.2,
        history: list[dict] | None = None,
        source_filter: str | None = None
    ) -> tuple[list[DocChunk], float, str | None]:
        """
        Cross-lingual hybrid search:
        - Normalizes Thanglish spelling and builds an English-expanded search query alongside the original query.
        - Queries ChromaDB (or in-memory dense vectors) with BOTH queries using the configured embedding model.
        - Deduplicates chunks, fuses dense similarity with soft BM25 lexical relevance, and returns top-k.
        - Never drops Tamil/Thanglish queries via an ASCII-only keyword pre-filter.
        - Falls back gracefully to BM25 search when chunks have no embeddings (e.g., unit tests).
        """
        if not self.chunks:
            col = init_chroma()
            if col is None or col.count() == 0:
                return [], 0.0, None

        candidates = self.chunks
        if source_filter:
            candidates = [c for c in candidates if c.source == source_filter]

        # Precompute BM25 lexical scores for hybrid boosting and fallback
        bm25_pairs = self._compute_bm25_scores(candidates, query, history=history) if candidates else []
        bm25_map: dict[tuple[str, int, str], float] = {
            (c.source, c.page, c.text): float(sc) for sc, c in bm25_pairs
        }
        best_bm25 = bm25_pairs[0][0] if bm25_pairs else 0.0

        # Build original + English-expanded queries (only add q_eng when non-English for faster CPU embedding)
        q_orig = (query or "").strip()
        is_non_english = detect_reply_language(q_orig) != "English"
        queries_to_embed = [q_orig]
        if is_non_english:
            q_eng = build_english_search_query(q_orig)
            if q_eng and q_eng.lower() != q_orig.lower():
                queries_to_embed.append(q_eng)

        has_embeddings = any(c.embedding is not None and len(c.embedding) > 0 for c in candidates)
        col = init_chroma()
        has_chroma = False
        if col is not None:
            try:
                if source_filter:
                    has_chroma = len((col.get(where={"source": source_filter}) or {}).get("ids", [])) > 0
                else:
                    has_chroma = col.count() > 0
            except Exception:
                has_chroma = False

        _last_perf_metrics["embed_ms"] = 0.0
        _last_perf_metrics["chroma_ms"] = 0.0

        if has_embeddings or has_chroma:
            t_emb_start = time.perf_counter()
            q_embs, q_err = generate_embeddings(queries_to_embed)
            _last_perf_metrics["embed_ms"] = (time.perf_counter() - t_emb_start) * 1000.0
            if q_embs and len(q_embs) > 0:
                merged_vec: dict[tuple[str, int, str], tuple[DocChunk, float]] = {}

                # Prefer ChromaDB vector search when indexed there
                t_chroma_start = time.perf_counter()
                if has_chroma:
                    chroma_res = self._chroma_vector_search(q_embs, k=k, source_filter=source_filter)
                    if chroma_res:
                        merged_vec.update(chroma_res)
                _last_perf_metrics["chroma_ms"] = (time.perf_counter() - t_chroma_start) * 1000.0

                # Also query in-memory embeddings if ChromaDB didn't have them (e.g. direct add_chunks tests)
                if not merged_vec and has_embeddings:
                    for emb in q_embs:
                        pairs, _, v_err = self.vector_search(
                            emb, k=max(k * 4, 8), threshold=0.0, source_filter=source_filter, return_scores=True
                        )
                        if not v_err:
                            for chunk, sc in pairs:
                                key = (chunk.source, chunk.page, chunk.text)
                                if key not in merged_vec or sc > merged_vec[key][1]:
                                    merged_vec[key] = (chunk, float(sc))

                if merged_vec:
                    best_vec_sim = max(sc for _, sc in merged_vec.values())
                    topic_tokens = self._extract_topic_tokens(q_orig)
                    expanded_tokens = [
                        t for t in expand_query_terms(q_orig, history=None)
                        if len(t) >= 3 and t not in self._GENERIC_TOPIC_STOPWORDS
                    ]
                    check_tokens = list(dict.fromkeys(topic_tokens + expanded_tokens))

                    scored_candidates: list[tuple[float, float, DocChunk]] = []
                    effective_min = max(0.20, threshold - 0.08)
                    for key, (chunk, vec_sim) in merged_vec.items():
                        lex_score = bm25_map.get(key, 0.0)
                        if vec_sim < threshold and not (vec_sim >= effective_min and lex_score >= 1.5):
                            continue
                        bm25_norm = min(1.0, lex_score / 6.0)
                        phrase_bonus = 0.0
                        if check_tokens:
                            _, p_hits, _ = self._chunk_rerank_score(chunk.text, q_orig, check_tokens)
                            if p_hits > 0:
                                phrase_bonus = min(0.06, 0.03 * p_hits)
                        fused = (0.85 * vec_sim) + (0.15 * bm25_norm) + phrase_bonus
                        scored_candidates.append((fused, vec_sim, chunk))

                    scored_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
                    top_items = scored_candidates[:k]
                    for fused, vec_sim, chunk in top_items:
                        print(
                            f"[Retrieval] Chunk: {chunk.source} (page {chunk.page + 1}) | vec_sim={vec_sim:.4f} | fused={fused:.4f}",
                            flush=True,
                        )
                    rel_chunks = [chunk for _, _, chunk in top_items]
                    effective_best = max(best_vec_sim, threshold if top_items else 0.0)
                    return rel_chunks, effective_best, None
            elif q_err:
                print(f"[Retrieval] Query embedding notice: {q_err}. Falling back to BM25.")

        # 2. BM25 fallback search (when chunks have no dense embeddings)
        try:
            if not candidates:
                return [], 0.0, None
            if not bm25_pairs:
                return candidates[:k], 1.0, None

            relevant_pairs = [(item[1], float(item[0])) for item in bm25_pairs if item[0] >= threshold][:k]
            log_pairs = relevant_pairs if relevant_pairs else [(item[1], float(item[0])) for item in bm25_pairs[:min(2, len(bm25_pairs))]]
            for chunk, sc in log_pairs:
                print(f"[Retrieval BM25] Chunk: {chunk.source} (page {chunk.page + 1}) | score={sc:.4f}", flush=True)
            relevant = [chunk for chunk, _ in relevant_pairs]
            return relevant, best_bm25, None

        except Exception as e:
            err_msg = f"Retrieval failed: {str(e)}"
            print(f"[Store Error] {err_msg}")
            return [], 0.0, err_msg


# Global store instance
_store = DocumentStore()

# Global rolling conversation history: [{"role": "user"|"assistant", "content": "...", "lang": "..."}]
_conversation_history: list[dict] = []


def get_conversation_history() -> list[dict]:
    return list(_conversation_history)


def clear_conversation_history():
    global _conversation_history
    _conversation_history = []


def add_conversation_turn(user_msg: str, assistant_msg: str, lang: str):
    global _conversation_history
    _conversation_history.append({"role": "user", "content": user_msg, "lang": lang})
    _conversation_history.append({"role": "assistant", "content": assistant_msg, "lang": lang})
    # Keep last 6 turns (3 interactions)
    if len(_conversation_history) > 6:
        _conversation_history = _conversation_history[-6:]


def get_text_splitter():
    """Create chunk splitter configured for fast CPU SLM RAG using CHUNK_SIZE from .env."""
    chunk_tokens = get_chunk_size()
    overlap_tokens = get_chunk_overlap()
    chunk_chars = max(100, chunk_tokens * 4)
    overlap_chars = max(10, overlap_tokens * 4)
    if RecursiveCharacterTextSplitter:
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_chars,
            chunk_overlap=overlap_chars,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""]
        )

    class FallbackSplitter:
        def split_text(self, text: str):
            chunks = []
            start = 0
            while start < len(text):
                end = min(start + chunk_chars, len(text))
                chunks.append(text[start:end])
                start += max(10, chunk_chars - overlap_chars)
            return chunks
    return FallbackSplitter()


def _split_table_columns(line: str) -> list[str]:
    """Split a table-like line into columns by pipe, tab, or 2+ spaces."""
    s = line.strip()
    if not s:
        return []
    if "|" in s:
        parts = [p.strip() for p in s.split("|")]
        if s.startswith("|") and parts and parts[0] == "":
            parts = parts[1:]
        if s.endswith("|") and parts and parts[-1] == "":
            parts = parts[:-1]
        return [p for p in parts if p]
    if "\t" in s:
        return [p.strip() for p in re.split(r"\t+", s) if p.strip()]
    return [p.strip() for p in re.split(r"\s{2,}", s) if p.strip()]


def _get_column_offsets(raw_line: str, cols: list[str]) -> list[int]:
    """Find character start offsets of each column in a space-aligned layout line."""
    offsets = []
    pos = 0
    for col in cols:
        idx = raw_line.find(col, pos)
        if idx == -1:
            idx = pos
        offsets.append(idx)
        pos = idx + len(col)
    return offsets


def _is_section_heading(stripped: str) -> bool:
    """
    Detect generic section headings:
    - Lines starting with a number and a title (e.g., '1. About the Shop')
    - Lines in ALL CAPS (with >= 3 letters)
    - Lines ending with a colon (e.g., 'Current Offers:')
    """
    if not stripped or len(stripped) > 90:
        return False
    if re.match(r"^[-*•]\s+", stripped):
        return False
    if re.match(r"^(q|a)\s*:", stripped, re.IGNORECASE):
        return False
    # Avoid treating multi-column lines as headings
    if len(_split_table_columns(stripped)) >= 2:
        return False

    # 1. Numbered heading (e.g., '1. About the Shop', '2.1 Pricing')
    if re.match(r"^\d+(?:\.\d+)*[.)]\s+[A-Za-z\u0B80-\u0BFF]", stripped):
        after_num = stripped.split(" ", 1)[1] if " " in stripped else ""
        if not stripped.endswith(("?", ".")) and "(Answer:" not in stripped and "(Expected:" not in stripped and ". " not in after_num:
            return True

    # 2. ALL CAPS heading
    alpha_count = sum(1 for c in stripped if c.isalpha())
    if alpha_count >= 3 and stripped == stripped.upper() and not stripped.endswith("?"):
        return True

    # 3. Ends with a colon
    if stripped.endswith(":") and len(stripped) >= 3:
        return True

    return False


def _is_table_header(cols: list[str], stripped: str) -> bool:
    """Detect column header lines generically without hardcoding column names."""
    if len(cols) < 2:
        return False
    if any(re.search(r"\d", c) for c in cols):
        return False
    if any(len(c) > 35 for c in cols):
        return False
    if stripped.endswith((".", "?", "!")):
        return False
    return True


def split_document_structured(pages_data: list[tuple[str, int]], splitter, filename: str) -> list[DocChunk]:
    """
    Generic structure-aware chunker:
    - Splits by section headings and prefixes every chunk with 'Section: <title>'.
    - Keeps each table/row-like line as its own chunk prefixed with section title and column headers.
    - Splits remaining prose with the normal text splitter, keeping Q:/A: pairs together.
    """
    chunks: list[DocChunk] = []
    current_section = ""
    prose_lines: list[str] = []
    prose_page = 0
    table_headers: list[str] | None = None
    header_offsets: list[int] | None = None
    active_row_cols: list[str] | None = None
    active_row_page = 0
    blank_since_row = False

    def flush_prose():
        nonlocal prose_lines
        if not prose_lines:
            return
        # Normalize prose lines, keeping Q: and A: together
        normalized_blocks: list[str] = []
        buf: list[str] = []
        for ln in prose_lines:
            if not ln:
                if buf:
                    normalized_blocks.append(" ".join(buf))
                    buf = []
            elif re.match(r"^q\s*:", ln, re.IGNORECASE):
                if buf:
                    normalized_blocks.append(" ".join(buf))
                    buf = []
                buf.append(ln)
            elif re.match(r"^a\s*:", ln, re.IGNORECASE):
                if buf:
                    buf.append("\n" + ln)
                else:
                    buf.append(ln)
            elif re.match(r"^[-*•]\s+", ln) or re.match(r"^\d+[.)]\s+", ln):
                if buf:
                    normalized_blocks.append(" ".join(buf))
                    buf = []
                buf.append(ln)
            else:
                buf.append(ln)
        if buf:
            normalized_blocks.append(" ".join(buf))

        prose_text = "\n\n".join(b.strip() for b in normalized_blocks if b.strip())
        if prose_text:
            for st in splitter.split_text(prose_text):
                clean = st.strip()
                if clean:
                    text_out = f"Section: {current_section}\n{clean}" if current_section else clean
                    chunks.append(DocChunk(text=text_out, source=filename, page=prose_page))
        prose_lines = []

    def flush_row():
        nonlocal active_row_cols
        if not active_row_cols:
            return
        cleaned_cols = [c.strip() for c in active_row_cols if c.strip()]
        if cleaned_cols:
            if table_headers and len(cleaned_cols) == len(table_headers):
                row_str = " | ".join(f"{h}: {v}" for h, v in zip(table_headers, cleaned_cols))
            else:
                row_str = " | ".join(cleaned_cols)
            parts = []
            if current_section:
                parts.append(f"Section: {current_section}")
            if table_headers:
                parts.append(f"Columns: {' | '.join(table_headers)}")
            parts.append(row_str)
            chunks.append(DocChunk(text="\n".join(parts), source=filename, page=active_row_page))
        active_row_cols = None

    for page_text, page_num in pages_data:
        for raw_line in page_text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                if active_row_cols is not None:
                    blank_since_row = True
                elif prose_lines and prose_lines[-1] != "":
                    prose_lines.append("")
                continue

            # Skip markdown divider lines (e.g. |---|---|)
            if re.match(r"^[\|\-\+\=\s:]+$", stripped):
                continue

            # Check if previous section heading had an unclosed parenthesis
            if current_section and current_section.count("(") > current_section.count(")") and len(stripped) <= 40:
                current_section = f"{current_section} {stripped}".strip()
                continue

            cols = _split_table_columns(raw_line)
            pipe_count = stripped.count("|")
            tab_count = len(re.findall(r"\t+", stripped))
            multispace_count = len(re.findall(r"\s{2,}", stripped))
            has_2plus_seps = (pipe_count >= 2) or (tab_count >= 2) or (multispace_count >= 2)
            has_any_sep = (pipe_count >= 1) or (tab_count >= 1) or (multispace_count >= 1)

            # Check continuation line for an active multi-column table row (no blank line before it)
            is_bullet_or_qa = bool(re.match(r"^([-*•]\s+|(q|a)\s*:|\d+[.)]\s+)", stripped, re.IGNORECASE))
            if (
                active_row_cols is not None
                and len(active_row_cols) >= 2
                and not blank_since_row
                and not has_2plus_seps
                and not is_bullet_or_qa
                and not _is_section_heading(stripped)
            ):
                if header_offsets and len(active_row_cols) == len(header_offsets):
                    indent = len(raw_line) - len(raw_line.lstrip())
                    col_idx = min(range(len(header_offsets)), key=lambda i: abs(header_offsets[i] - indent))
                    active_row_cols[col_idx] = f"{active_row_cols[col_idx]} {stripped}".strip()
                else:
                    active_row_cols[-1] = f"{active_row_cols[-1]} {stripped}".strip()
                continue

            # Close any open row before handling a new line
            flush_row()

            # 1. Section heading
            if _is_section_heading(stripped):
                flush_prose()
                table_headers = None
                header_offsets = None
                current_section = stripped
                continue

            # 2. Table header line
            if has_any_sep and _is_table_header(cols, stripped):
                flush_prose()
                table_headers = cols
                header_offsets = _get_column_offsets(raw_line, cols) if ("|" not in stripped and "\t" not in stripped) else None
                continue

            # 3. Table-like or row-like line
            in_prose_paragraph = bool(prose_lines and prose_lines[-1] != "")
            has_price_or_num_pattern = bool(
                re.search(r"(?:Rs\.?|INR|₹|\$|€|£)\s*\d|\b\d[\d,]*\s*-\s*\d[\d,]*\b", stripped, re.IGNORECASE)
            )
            is_row_line = False
            if not is_bullet_or_qa:
                if has_2plus_seps:
                    is_row_line = True
                elif table_headers is not None and has_any_sep:
                    is_row_line = True
                elif not in_prose_paragraph and has_price_or_num_pattern and len(stripped) <= 140 and not re.search(r"[.?!]\s+[A-Z]", stripped):
                    is_row_line = True

            if is_row_line:
                flush_prose()
                active_row_cols = cols if len(cols) >= 2 else [stripped]
                active_row_page = page_num
                blank_since_row = False
                continue

            # 4. Regular prose line
            if table_headers is not None and not has_any_sep:
                # Prose resumed after table
                table_headers = None
                header_offsets = None
            if not prose_lines:
                prose_page = page_num
            prose_lines.append(stripped)

        # Flush at page boundary so every chunk retains its exact PDF page number
        flush_row()
        flush_prose()

    return chunks


def process_document(file_path: str, replace_existing: bool = True) -> int:
    """
    Extract text from PDF or TXT, split into structure-aware chunks,
    generate embeddings, store in ChromaDB, and verify indexing succeeded.
    By default, uploading a new document replaces previous documents unless replace_existing=False.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    filename = os.path.basename(file_path)
    ext = os.path.splitext(filename)[1].lower()
    pages_data = []

    if ext == ".pdf":
        if not HAS_PYPDF:
            raise RuntimeError("pypdf is not installed; cannot extract text from PDF files.")
        try:
            reader = PdfReader(file_path)
            for page_idx, page in enumerate(reader.pages):
                page_text = ""
                try:
                    page_text = page.extract_text(extraction_mode="layout") or ""
                except (TypeError, ValueError):
                    page_text = ""
                if not page_text.strip():
                    page_text = page.extract_text() or ""
                if page_text.strip():
                    pages_data.append((page_text, page_idx))
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"Failed to read PDF '{filename}': {str(e)}")
    elif ext in [".txt", ".md"]:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(file_path, "r", encoding="latin-1", errors="ignore") as f:
                content = f.read()
        pages_data.append((content, 0))
    else:
        raise ValueError(f"Unsupported file format: {ext}")

    if not pages_data:
        raise ValueError(f"Document '{filename}' appears to be empty or contains no extractable text.")

    # Scanned / image-only PDF guard: require at least 50 meaningful characters total
    total_chars = sum(len(text.strip()) for text, _ in pages_data)
    if ext == ".pdf" and total_chars < 50:
        raise ValueError(
            f"No extractable text found in '{filename}'. "
            "This PDF may be a scanned image. "
            "OCR software (such as Adobe Acrobat, Tesseract, or Google Docs) "
            "is required to extract text from image-based PDFs before uploading."
        )

    splitter = get_text_splitter()
    new_chunks = split_document_structured(pages_data, splitter, filename)
    if not new_chunks:
        raise ValueError(f"Document '{filename}' produced zero readable text chunks.")

    # Check if identical document is already indexed with embeddings to avoid re-embedding unchanged documents
    clean_name = os.path.basename(filename)
    existing_chunks = [c for c in _store.chunks if c.source == clean_name and c.embedding is not None]
    if existing_chunks and len(existing_chunks) == len(new_chunks):
        if all(c.text == e.text for c, e in zip(new_chunks, existing_chunks)):
            _store.add_chunks(clean_name, existing_chunks, replace_existing=replace_existing, strict_chroma=True)
            verified_ok, verified_cnt = _store.verify_document_indexed(clean_name)
            if not verified_ok or verified_cnt == 0:
                raise RuntimeError(f"ChromaDB verification failed for '{clean_name}': 0 chunks found after indexing.")
            clear_query_cache()
            print(f"[Store] Reusing existing embeddings for '{clean_name}' ({verified_cnt} verified in ChromaDB).", flush=True)
            return len(existing_chunks)

    # Generate embeddings using configured Ollama embedding model (batch in groups of 32)
    texts = [c.text for c in new_chunks]
    all_embs: list[list[float]] = []
    batch_size = 32
    for start_idx in range(0, len(texts), batch_size):
        batch = texts[start_idx:start_idx + batch_size]
        embs, emb_err = generate_embeddings(batch)
        if emb_err or not embs or len(embs) != len(batch):
            raise RuntimeError(
                f"Embedding generation failed for '{clean_name}' using '{get_embedding_model_name()}': "
                f"{emb_err or 'embedding count mismatch'}"
            )
        all_embs.extend(embs)

    for idx, emb in enumerate(all_embs):
        new_chunks[idx].embedding = emb
    print(f"[Store] Generated {len(all_embs)} embeddings using '{get_embedding_model_name()}' for '{clean_name}'.", flush=True)

    _store.add_chunks(clean_name, new_chunks, replace_existing=replace_existing, strict_chroma=True)
    verified_ok, verified_cnt = _store.verify_document_indexed(clean_name)
    if not verified_ok or verified_cnt != len(new_chunks):
        raise RuntimeError(
            f"Indexing verification failed for '{clean_name}': expected {len(new_chunks)} chunks in ChromaDB, found {verified_cnt}."
        )

    clear_query_cache()
    print(f"Indexed & verified {len(new_chunks)} chunks for '{clean_name}' in ChromaDB. Documents: {list(_store.file_registry.keys())}", flush=True)
    return len(new_chunks)


_last_invocation_error = {"ollama": None, "groq": None}
_ollama_status_cache = {"result": None, "timestamp": 0.0}
_STATUS_CACHE_TTL = 30.0


def check_ollama_status(force: bool = False) -> dict:
    """Ping Ollama API to verify availability and list installed models (cached for 30s)."""
    now = time.time()
    if not force and _ollama_status_cache["result"] is not None:
        if (now - _ollama_status_cache["timestamp"]) < _STATUS_CACHE_TTL:
            return _ollama_status_cache["result"]

    base_url = get_ollama_base_url()
    try:
        req = urllib.request.Request(f"{base_url}/api/tags", headers={"User-Agent": "RAG-Chatbot"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            models = [m.get("name", "") for m in data.get("models", [])]
            res = {"online": True, "models": models, "error": None}
            _ollama_status_cache["result"] = res
            _ollama_status_cache["timestamp"] = now
            return res
    except urllib.error.URLError as e:
        err_msg = str(e.reason) if hasattr(e, "reason") else str(e)
        print(f"[Ollama] Connection failed ({base_url}): {err_msg}")
        res = {"online": False, "models": [], "error": err_msg}
        _ollama_status_cache["result"] = res
        _ollama_status_cache["timestamp"] = now
        return res
    except Exception as e:
        print(f"[Ollama] Unexpected error checking status: {e}")
        res = {"online": False, "models": [], "error": str(e)}
        _ollama_status_cache["result"] = res
        _ollama_status_cache["timestamp"] = now
        return res


def get_active_model(status: dict | None = None) -> tuple[str, bool]:
    """
    Returns (model_name, is_available).
    Checks if configured MODEL_NAME is installed, or auto-falls back to the first available model.
    """
    configured = get_configured_model()
    if status is None:
        status = check_ollama_status()
    if not status["online"] or not status["models"]:
        return configured, False

    if configured:
        for m in status["models"]:
            if m == configured or m.startswith(f"{configured}:") or configured.startswith(f"{m}:"):
                return m, True
        print(f"[Ollama WARNING] Configured MODEL_NAME='{configured}' is not pulled in Ollama. "
              f"Run: ollama pull {configured} (falling back to: {status['models'][0]})", flush=True)
    else:
        print(f"[Ollama WARNING] MODEL_NAME is not set in .env. Falling back to: {status['models'][0]}")

    return status["models"][0], True


# ---------------------------------------------------------------------------
# FIX 2 & FIX 4: System Prompts & Multi-Language Fixed Responses
# ---------------------------------------------------------------------------

def get_language_system_line(lang: str) -> str:
    """Explicit instruction line placed at the top of the system prompt."""
    norm = (lang or "English").strip().lower()
    if norm in ("tanglish", "thanglish"):
        return (
            "Reply ONLY in natural conversational Tanglish (spoken Tamil written using English letters). "
            "Do NOT write pure English sentences and do NOT output Tamil script. "
            "Keep product names, ingredients, numbers, prices, and technical terms in English when natural."
        )
    elif norm == "tamil":
        return (
            "Reply ONLY in natural Tamil script (தமிழ்). "
            "Keep product names, numbers, prices, and technical terms unchanged when natural. "
            "Do NOT append English translations."
        )
    return "Reply ONLY in clear, natural English."


def get_missing_info_response(query: str, lang: str = "English") -> str:
    """Polite document-grounded fallback message when requested detail is missing from the uploaded PDF."""
    norm = (lang or "english").strip().lower()
    if norm in ("tanglish", "thanglish"):
        return "Neenga upload panna document-la andha information kidaikkala bro."
    elif norm == "tamil":
        return "நீங்கள் upload செய்த document-ல் அந்தத் தகவல் கிடைக்கவில்லை."
    return "I couldn't find that information in the uploaded document."


def get_slm_rag_prompt(lang: str = "English", is_list: bool = False) -> str:
    top_line = get_language_system_line(lang)
    missing_phrase = get_missing_info_response("", lang)
    norm = (lang or "English").strip().lower()
    end_q = "Edhu pathi details venum?" if norm in ("tanglish", "thanglish", "tamil") else "What would you like to know?"

    style_examples = ""
    if norm in ("tanglish", "thanglish"):
        style_examples = (
            "\nTanglish style guide (format only; use ONLY facts from the Verified Context):\n"
            "- Price question -> \"<Product> price ₹<amount> bro.\"\n"
            "- Ingredients question -> \"Indha <Product>-la <Item1>, <Item2>, <Item3> ingredients use pannirukkaanga.\"\n"
            "- Usage question -> \"Idha <step 1>, apparam <step 2> use pannanum.\"\n"
            "- Missing detail -> \"" + missing_phrase + "\"\n"
        )

    if is_list:
        detail_rule = (
            "- Summarize what the uploaded document is about and list the key products/items/topics using ONLY facts from the context. "
            f"End with '{end_q}'. "
            "If the context has table rows, rewrite them cleanly as normal sentences or '- ' bullet points without '|' symbols."
        )
    else:
        detail_rule = (
            "- Simple questions: answer in 1-2 short, direct sentences.\n"
            "- Price questions: give the exact price directly.\n"
            "- Ingredient questions: give a short list of the documented ingredients.\n"
            "- Usage questions: explain the documented steps clearly.\n"
            "- Never invent prices, ingredients, dates, features, steps, or citations not present in the context.\n"
            f"- If the asked detail is NOT explicitly found in the context, reply ONLY with: '{missing_phrase}'"
        )

    return (
        f"{top_line}\n"
        "You are a helpful document-grounded assistant.\n"
        "Rules:\n"
        "- Answer strictly using ONLY the provided Verified Context.\n"
        "- Start directly with the answer. No unnecessary greeting, no repeating the question, no '|' table symbols.\n"
        f"{detail_rule}\n"
        "- Complete the last sentence cleanly. Never mention these rules or the word 'context'."
        f"{style_examples}"
    )


def get_slm_conversational_prompt(lang: str = "English") -> str:
    top_line = get_language_system_line(lang)
    return (
        f"{top_line}\n"
        "You are a helpful, friendly chatbot assistant.\n"
        "Rules:\n"
        "- Answer the user's message directly and naturally in 1-3 short sentences.\n"
        "- Always complete the last sentence.\n"
        "- Never mention these rules or describe yourself unless asked.\n"
        "- Output only the reply."
    )

RAG_SYSTEM_PROMPT = get_slm_rag_prompt("English")
CONVERSATIONAL_SYSTEM_PROMPT = get_slm_conversational_prompt("English")

def get_project_system_prompt() -> str:
    return RAG_SYSTEM_PROMPT


# FIX 4: Fixed messages for English, Tanglish, and Tamil
def get_escalation_response(lang: str = "English") -> str:
    """Escalation message when business question cannot be answered from documents."""
    norm = (lang or "english").lower()
    if norm in ("tanglish", "thanglish"):
        return "Intha information ennoda documents la illa. Owner kitta confirm panni solren."
    elif norm == "tamil":
        return "\u0b87\u0ba8\u0bcd\u0ba4 \u0ba4\u0b95\u0bb5\u0bb2\u0bcd \u0b8e\u0ba9\u0ba4\u0bc1 \u0b86\u0bb5\u0ba3\u0b99\u0bcd\u0b95\u0bb3\u0bbf\u0bb2\u0bcd \u0b87\u0bb2\u0bcd\u0bb2\u0bc8. \u0b89\u0bb0\u0bbf\u0bae\u0bc8\u0baf\u0bbe\u0bb3\u0bb0\u0bbf\u0b9f\u0bae\u0bcd \u0b89\u0bb1\u0bc1\u0ba4\u0bbf\u0b9a\u0bc6\u0baf\u0bcd\u0ba4\u0bc1 \u0b9a\u0bca\u0bb2\u0bcd\u0b95\u0bbf\u0bb1\u0bc7\u0ba9\u0bcd."
    return "This information is not in my documents. I will confirm with the owner and let you know."


def get_retrieval_error_response(lang: str = "english") -> str:
    """Message when document retrieval encounters a technical error (distinct from missing info)."""
    norm = (lang or "english").lower()
    if norm in ("tanglish", "thanglish"):
        return "Retrieval error kaaranamaaga documents-a access panna mudiyala. Dayavu seidhu marupadiyum try pannunga."
    elif norm == "tamil":
        return "மீட்டெடுப்பு பிழை காரணமாக document-ஐ அணுக முடியவில்லை. தயவுசெய்து மீண்டும் முயற்சிக்கவும்."
    return "The uploaded document could not be accessed due to a retrieval error. Please retry your query."

# ---------------------------------------------------------------------------
# Greetings, Identity & Deterministic Fallbacks
# ---------------------------------------------------------------------------

def is_identity_question(query: str) -> bool:
    """Check if query is asking who/what the bot is or what it can do."""
    q_clean = query.strip().lower()
    patterns = [
        r"\bwho are you\b",
        r"\bwhat are you\b",
        r"\bwhat model\b",
        r"\bwhat kind of model\b",
        r"\bare you (an? )?(llm|slm|large language model|small language model)\b",
        r"\b(are you|aren't you) a (llm|slm|large language model|small language model)\b",
        r"\b(slm or llm|llm or slm)\b",
        r"\btell me about yourself\b",
        r"\bwhat is your (purpose|role|name)\b",
        r"\bwhat can you do\b",
        r"\bwhat is your purpose\b",
        r"\b(nee|neenga) (yaaru?|yaar)\b",

        r"நீ யார்|நீங்கள் யார்|உன் பெயர்|உங்கள் பெயர்"
    ]
    return any(re.search(pat, q_clean) for pat in patterns)


def get_identity_response(lang: str = "english") -> str:
    """Short, direct self-introduction in the customer's language style."""
    norm = (lang or "").lower()
    if norm == "tamil":
        return "நான் BizBot, உங்கள் business assistant. எங்கள் products, price, offers, delivery பற்றி கேளுங்கள், நான் help பண்றேன்."
    elif norm in ("thanglish", "tanglish"):
        return "Naan BizBot, ungal business assistant. Engal products, price, offers, delivery pathi kelunga, naan help panren."
    return "I am BizBot, your business assistant. I can help you with our products, prices, offers and delivery."


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# CHANGE 1: Instant Greeting Handler (Regex with repeated letters, No LLM, < 1ms)
# ---------------------------------------------------------------------------

def get_greeting_reply(query: str) -> str | None:
    """
    Detect greetings with regex supporting repeated letters and variants:
    hi, hii, hiii, hello, helloo, hey, heyy, hai, haii, vanakkam, vanakam,
    good morning, good afternoon, good evening, gm, hlo, hola.
    Matches the whole message after trimming spaces and punctuation.
    Returns a fixed ONE-LINE reply instantly (no LLM, no retrieval, under 100ms):
      - English: "Hello! How can I help you?" (or "Hello! Welcome to {BUSINESS_NAME}. How can I help you?")
      - Tanglish / Tamil: "Vanakkam! Enna help venum?"
      - Good morning/afternoon/evening: "Good {word}! How can I help you?"
    Returns None if not a greeting.
    """
    clean = re.sub(r'^[^\w\s஀-௿]+|[^\w\s஀-௿]+$', '', query.strip()).strip().lower()
    clean = re.sub(r'\s+', ' ', clean)
    if not clean:
        return None

    # Allowed optional short suffix like 'bro', 'pa', 'there', 'all', 'team', 'sir', 'ji'
    suffix = r'(?:[\s,]+(bro|pa|there|all|team|sir|ji|friend|everyone))?$'

    # 1. Good morning / afternoon / evening / gm
    m_time = re.match(r'^(good\s+(morning|afternoon|evening)|gm)' + suffix, clean)
    if m_time:
        matched_str = m_time.group(1)
        if matched_str == 'gm' or 'morning' in matched_str:
            time_word = 'morning'
        elif 'afternoon' in matched_str:
            time_word = 'afternoon'
        else:
            time_word = 'evening'
        return f"Good {time_word}! How can I help you?"

    # 2. Tanglish / Tamil greeting (vanakkam, vanakam, வணக்கம், etc.)
    m_tamil = re.match(r'^(vanak+a+m|வணக்கம்|காலை\s+வணக்கம்|மாலை\s+வணக்கம்)' + suffix, clean)
    if m_tamil:
        if re.search(r"[\u0B80-\u0BFF]", query):
            return "வணக்கம்! நான் BizBot. உங்களுக்கு எப்படி உதவ முடியும்?"
        return "Vanakkam! Naan BizBot. Enna help venum?"

    # 3. English greeting (hi, hii, hiii, hello, helloo, hey, heyy, hai, haii, hlo, hola)
    m_eng = re.match(r'^(h+i+|h+e+l+l*o+|h+e+y+|h+a+i+|h+l+o+|h+o+l+a+)' + suffix, clean)
    if m_eng:
        biz_name = os.getenv("BUSINESS_NAME", "").strip()
        if biz_name:
            return f"Hello! Welcome to {biz_name}. How can I help you?"
        return "Hello! I'm BizBot. How can I help you?"

    return None

# CHANGE 1: Instant Greeting & Small Talk Handler (< 100 ms, No LLM / No Store)
# ---------------------------------------------------------------------------

def classify_smalltalk(query: str) -> tuple[bool, str | None, str | None]:
    """
    Detect greetings and small talk with simple rules (regex/keyword list, no LLM call).
    Supports English, Tamil, and Tanglish.
    Returns (is_smalltalk, fixed_reply, category).
    Runs in under 1 ms with zero model or retrieval overhead.
    """
    q_raw = query.strip()
    q_clean = q_raw.lower()
    q_norm = re.sub(r"[^\w\s\u0B80-\u0BFF-]", " ", q_clean).strip()
    q_norm = re.sub(r"\s+", " ", q_norm)

    if not q_norm:
        return False, None, None

    lang = detect_language_style(q_raw)

    # 0. Primary greeting check (instant regex matching)
    greet_reply = get_greeting_reply(q_raw)
    if greet_reply:
        return True, greet_reply, "greeting"

    # 1. Closer & polite replies (whole-message match after trimming spaces & punctuation)
    q_closer = re.sub(r"[^\w\s\u0B80-\u0BFF]", "", q_clean)
    q_closer = re.sub(r"\s+", " ", q_closer).strip()

    _ok_words = {
        "ok", "okay", "okk", "k", "kk", "alright", "fine", "cool", "sure",
        "super", "nice", "understood", "done", "aama", "seri", "seripa", "sari",
    }
    _ok_phrases = {"got it", "ok ok", "seri seri", "ok fine", "ok sure", "okay fine"}
    _thanks_words = {"thanks", "thx", "tq", "ty", "nandri"}
    _thanks_phrases = {
        "thank you", "thank u", "many thanks", "thanks a lot", "thanks so much",
        "romba nandri", "mikka nandri", "thanks bro", "thanks pa",
    }
    _bye_words = {"bye", "goodbye", "cya", "gn", "podhum", "poittu", "kelambren", "varata"}
    _bye_phrases = {
        "bye bye", "good bye", "see you", "see you later", "take care",
        "good night", "thats all", "that s all", "athu podhum", "adhu podhum",
        "poittu varen", "bye bro", "bye pa", "varata bro",
    }
    _tanglish_closer_markers = {"seri", "seripa", "sari", "aama", "nandri", "romba", "mikka", "athu", "adhu", "podhum", "poittu", "varen", "kelambren", "varata"}

    closer_tokens = q_closer.split()
    all_closer_words = _ok_words | _thanks_words | _bye_words | {"got", "it", "thank", "you", "u", "many", "a", "lot", "so", "much", "romba", "mikka", "bro", "pa", "good", "bye", "see", "later", "take", "care", "night", "thats", "that", "s", "all", "athu", "adhu", "varen"}

    is_whole_closer = bool(closer_tokens) and (
        q_closer in (_ok_phrases | _thanks_phrases | _bye_phrases)
        or (len(closer_tokens) <= 4 and all(t in all_closer_words for t in closer_tokens))
    )

    if is_whole_closer:
        is_tanglish_closer = (lang in ("thanglish", "tamil")) or any(t in _tanglish_closer_markers for t in closer_tokens)
        has_bye = (q_closer in _bye_phrases) or any(t in _bye_words for t in closer_tokens) or any(p in q_closer for p in _bye_phrases)
        has_thanks = (q_closer in _thanks_phrases) or any(t in _thanks_words for t in closer_tokens) or any(p in q_closer for p in _thanks_phrases)

        if has_bye:
            if is_tanglish_closer:
                reply = random.choice([
                    "Seri, nandri! Naalaikku paapom.",
                    "Seri pa, bye! Vera help venum na eppovum kelunga.",
                ])
            else:
                reply = random.choice([
                    "Bye, have a nice day!",
                    "See you! Feel free to reach out anytime.",
                ])
            return True, reply, "bye"

        if has_thanks:
            if is_tanglish_closer:
                reply = random.choice([
                    "Nandri! Vera help venum na kelunga.",
                    "Romba nandri! Edhavadhu venum na kelunga.",
                ])
            else:
                reply = random.choice([
                    "You're welcome! Happy to help.",
                    "Glad I could help!",
                ])
            return True, reply, "thanks"

        # Default closer: ok / fine / seri / super / nice / got it / understood
        if is_tanglish_closer:
            reply = random.choice([
                "Seri! Vera edhavadhu venum na kelunga.",
                "Seri pa! Vera details venum na kelunga.",
            ])
        else:
            reply = random.choice([
                "Sure! Let me know if you need anything else.",
                "Okay! Feel free to ask me anything.",
            ])
        return True, reply, "ok"

    # 4. Greetings
    greeting_patterns = [
        r"^(hi|hii|hiii|hello|hey|howdy|greetings|hola|heya|yo)$",
        r"^(good morning|good afternoon|good evening|good day)$",
        r"^(how are you|how are you doing|how do you do|how r u|how are u)$",
        r"^(what'?s up|sup)$",
        r"^(vanakkam|vaazhthukkal|vanakkam bro|hello bro|hi bro)$",
        r"^(epdi irukinga|eppadi irukkeenga|eppadi irukkinga|nalla irukingala)$",
        r"^(வணக்கம்|காலை வணக்கம்|மாலை வணக்கம்|எப்படி இருக்கிறீர்கள்|நலமா)$",
        r"\b(good morning|good evening|good afternoon|how are you)\b",
        r"\b(vanakkam|epdi irukinga|eppadi irukkeenga)\b"
    ]
    if any(re.search(p, q_norm) for p in greeting_patterns):
        if lang == "tamil":
            return True, "வணக்கம்! நான் BizBot. உங்களுக்கு எப்படி உதவ முடியும்?", "greeting"
        elif lang == "thanglish" or "vanakkam" in q_norm:
            return True, "Vanakkam! Naan BizBot. Enna help venum?", "greeting"
        return True, "Hello! I'm BizBot. How can I help you?", "greeting"

    return False, None, None


def is_greeting(query: str) -> bool:
    """Check if query is a greeting."""
    return get_greeting_reply(query) is not None

def is_about_question(query: str) -> bool:
    """
    Detect questions asking what the bot/document is about,
    what it can explain, or what the business does.
    These are routed to a RAG summary call, NOT a fixed response.
    """
    q = query.strip().lower()
    patterns = [
        r"\bnee edha pathi\b",
        r"\bnee ethu pathi\b",
        r"\bnee edhukku\b",
        r"\bun kitta enna details\b",
        r"\benna details irukku\b",
        r"\bwhat details do you have\b",
        r"\bwhat (is this|is it) about\b",
        r"\bwhat can you (tell|explain|say)\b",
        r"\bwhat do you (do|explain|cover|know about|have)\b",
        r"\bwhat (are you|is this)\b",
        r"\bwho are you\b",
        r"\btell me about (this|yourself|your (shop|store|business))\b",
        r"\babout (this|your (shop|store|business))\b",
        r"\bivan (edha|edhula) pathi\b",
    ]
    return any(re.search(p, q) for p in patterns)


def get_greeting_response(lang: str = "english") -> str:
    """Fixed greeting response under 100ms."""
    if lang in ("tamil", "thanglish"):
        return get_greeting_reply("vanakkam") or "Vanakkam! Naan BizBot. Enna help venum?"
    return get_greeting_reply("hi") or "Hello! I'm BizBot. How can I help you?"

# ---------------------------------------------------------------------------
# CHANGE 2: Business Intent Detection (Price, Stock, Policy, Delivery, etc.)
# ---------------------------------------------------------------------------

BUSINESS_PATTERNS = [
    # English keywords
    r"\b(price|prices|pricing|rate|rates|cost|costs|charge|charges|fee|fees)\b",
    r"\b(offer|offers|deal|deals|discount|discounts|coupon|coupons|promo|promotion)\b",
    r"\b(delivery|deliver|delivering|shipping|ship|courier|dispatch)\b",
    r"\b(timing|timings|hours|schedule|opening|closing|open|close|working days)\b",
    r"\b(address|location|where is|landmark|store location|shop address|contact)\b",
    r"\b(policy|policies|terms|condition|conditions)\b",
    r"\b(refund|refunds|return|returns|cancellation|cancel|money back|exchange)\b",
    r"\b(availability|available|in stock|out of stock|stock|stocks)\b",
    r"\b(order|orders|ordering|buy|purchase|cart)\b",
    r"\b(product|products|item|items|catalog|catalogue|menu)\b",
    r"\b(ingredient|ingredients|contents|composition|formula|usage|directions|steps|benefits|features|safe|safety|side effects)\b",
    r"\b(document|documents|pdf|summary|summarize)\b",
    r"\b(warranty|guarantee)\b",
    r"\b(payment|upi|gpay|cod|cash on delivery)\b",
    # Tanglish keywords
    r"\b(vilai|vila|rate-u|rateu|evvalavu|evalo|evlo|ethana|panam|kaasu|kassu)\b",
    r"\b(offera|offer-a|thallubadi|thallubadiye)\b",
    r"\b(anupa|anupuvangala|anuppu|varum|eppo varum)\b",
    r"\b(neram|thirappu|moodum|kadai|enga irukku|edam|engayavathu)\b",
    r"\b(thirumba|thirumbi|kaasu thirumba)\b",
    r"\b(vaanga|vaangalam|kedaikuma|kidaikkuma|kidaikuma|irukka|iruka|porul|porutkal)\b",
    r"\b(indha|intha|idhula|ithula|adhula|athula|pannirukanga|pannirukkaanga|sollirukanga|pannanum|pananum|epdi|eppadi|epadi|edhuku|ethuku|use aagum)\b",
    # Tamil keywords
    r"(விலை|கட்டணம்|மதிப்பு|சலுகை|தள்ளுபடி|டெலிவரி|நேரம்|முகவரி|இருப்பிடம்|பொருட்கள்|பொருள்|இருப்பு|ஆர்டர்|பணம் திரும்ப|ரீஃபண்ட்|பயன்படுத்த|பயன்|பாதுகாப்பு|எப்படி)"
]

def is_business_question(query: str) -> bool:
    """Detect whether the query is related to uploaded document / business / product matters."""
    q = query.lower()
    return any(re.search(pat, q) for pat in BUSINESS_PATTERNS)


def clean_model_output(text: str, target_lang: str) -> str:
    """Strips parenthetical translation artifacts and prompt-leak sentences."""
    if not text:
        return text
    clean = text.strip()
    norm_lang = (target_lang or "").strip().lower()
    # Strip (Translation: ...) or (In English: ...) if model appended it for non-English styles
    if norm_lang in ("tamil", "thanglish", "tanglish"):
        clean = re.sub(
            r"\n*\((Translation|In English|English|Meaning|This project|Note):?[^\)]+\)\s*$",
            "",
            clean,
            flags=re.IGNORECASE,
        )
    # Strip prompt-leak sentences
    _leak_patterns = [
        r"[^.!?\n]*I will only use[^.!?\n]*[.!?]",
        r"[^.!?\n]*designed to answer[^.!?\n]*[.!?]",
        r"[^.!?\n]*based on the provided documentation[^.!?\n]*[.!?]",
        r"[^.!?\n]*based on the provided context[^.!?\n]*[.!?]",
        r"[^.!?\n]*2-4 sentences[^.!?\n]*[.!?]",
        r"[^.!?\n]*2 to 4 sentences[^.!?\n]*[.!?]",
        r"[^.!?\n]*I will respond in[^.!?\n]*[.!?]",
        r"[^.!?\n]*I am an assistant designed[^.!?\n]*[.!?]",
        r"[^.!?\n]*I am a chatbot designed[^.!?\n]*[.!?]",
        r"[^.!?\n]*the context provided[^.!?\n]*[.!?]",
        r"[^.!?\n]*Verified Context[^.!?\n]*[.!?]",
    ]
    for pattern in _leak_patterns:
        clean = re.sub(pattern, "", clean, flags=re.IGNORECASE)
    # Collapse extra whitespace/newlines introduced by removals
    clean = re.sub(r'\n{3,}', '\n\n', clean)
    clean = re.sub(r'  +', ' ', clean)
    return clean.strip()



# ---------------------------------------------------------------------------
# Ollama and Groq Invocation
# ---------------------------------------------------------------------------

def _invoke_ollama(prompt: str, system: str | None = None, num_predict: int | None = None) -> tuple[str | None, str | None]:
    """
    Invoke Ollama with automatic model detection, keep_alive, system prompt support,
    and graceful fallbacks. Returns (response_text, error_message).
    """
    global _last_invocation_error
    _last_invocation_error["ollama"] = None

    base_url = get_ollama_base_url()
    status = check_ollama_status()
    if not status["online"]:
        err = f"Cannot connect to Ollama at {base_url} ({status.get('error', 'connection refused')})"
        _last_invocation_error["ollama"] = err
        return None, err

    if not status["models"]:
        configured = get_configured_model()
        err = f"No models downloaded in Ollama yet. Run `ollama pull {configured}` to install it."
        _last_invocation_error["ollama"] = err
        return None, err

    model, is_available = get_active_model(status)
    if not is_available:
        err = f"Configured model '{get_configured_model()}' is not available."
        _last_invocation_error["ollama"] = err
        return None, err

    predict_limit = num_predict if num_predict is not None else get_num_predict()

    # 1. Direct HTTP call to Ollama /api/generate
    try:
        url = f"{base_url}/api/generate"
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": get_keep_alive(),
            "options": {
                "num_ctx": get_num_ctx(),
                "num_predict": predict_limit,
                "temperature": get_temperature()
            }
        }
        if system:
            payload["system"] = system

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "RAG-Chatbot"}
        )
        with urllib.request.urlopen(req, timeout=get_ollama_timeout()) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            _last_perf_metrics["load_s"] = data.get("load_duration", 0) / 1e9
            _last_perf_metrics["prompt_eval_s"] = data.get("prompt_eval_duration", 0) / 1e9
            _last_perf_metrics["eval_s"] = data.get("eval_duration", 0) / 1e9
            _last_perf_metrics["prompt_tokens"] = data.get("prompt_eval_count", 0)
            _last_perf_metrics["eval_tokens"] = data.get("eval_count", 0)
            res = data.get("response", "").strip()
            if res:
                return res, None
            else:
                err = f"Model '{model}' returned an empty response."
                _last_invocation_error["ollama"] = err
                return None, err
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        err = f"Ollama HTTP error {e.code}: {body[:200]}"
        print(f"[Ollama] {err}")
        _last_invocation_error["ollama"] = err
    except Exception as e:
        err = f"Ollama generation error: {str(e)}"
        print(f"[Ollama] {err}")
        _last_invocation_error["ollama"] = err

    # 2. Fallback to LangChain OllamaLLM if direct HTTP failed
    if HAS_LANGCHAIN_OLLAMA:
        try:
            full_prompt = f"{system}\n\n{prompt}" if system else prompt
            llm = OllamaLLM(
                model=model,
                base_url=base_url,
                sync_client_kwargs={"timeout": get_ollama_timeout()},
                num_ctx=get_num_ctx(),
                num_predict=predict_limit,
                temperature=get_temperature(),
                keep_alive=get_keep_alive()
            )
            res = llm.invoke(full_prompt)
            if res and res.strip():
                return res.strip(), None
        except Exception as e:
            print(f"[Ollama] LangChain invoke notice ({e})")

    return None, _last_invocation_error["ollama"]


def _stream_ollama(prompt: str, system: str | None = None, num_predict: int | None = None):
    """Stream tokens directly from Ollama /api/generate line-by-line."""
    base_url = get_ollama_base_url()
    status = check_ollama_status()
    if not status["online"] or not status["models"]:
        err_msg = status.get("error") or "Ollama is offline or no models available"
        raise RuntimeError(err_msg)

    model, is_available = get_active_model(status)
    if not is_available:
        raise RuntimeError(f"Configured model '{get_configured_model()}' is not available.")

    predict_limit = num_predict if num_predict is not None else get_num_predict()

    url = f"{base_url}/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": get_keep_alive(),
        "options": {
            "num_ctx": get_num_ctx(),
            "num_predict": predict_limit,
            "temperature": get_temperature()
        }
    }
    if system:
        payload["system"] = system

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "RAG-Chatbot"}
    )
    timeout_val = get_ollama_timeout()
    try:
        with urllib.request.urlopen(req, timeout=timeout_val) as resp:
            for line in resp:
                if line.strip():
                    item = json.loads(line.decode("utf-8"))
                    token = item.get("response", "")
                    if token:
                        yield token
                    if item.get("done", False):
                        _last_perf_metrics["load_s"] = item.get("load_duration", 0) / 1e9
                        _last_perf_metrics["prompt_eval_s"] = item.get("prompt_eval_duration", 0) / 1e9
                        _last_perf_metrics["eval_s"] = item.get("eval_duration", 0) / 1e9
                        _last_perf_metrics["prompt_tokens"] = item.get("prompt_eval_count", 0)
                        _last_perf_metrics["eval_tokens"] = item.get("eval_count", 0)
                        break
    except Exception:
        _ollama_status_cache["result"] = None
        raise


def _invoke_groq(prompt: str) -> tuple[str | None, str | None]:
    """Fallback: call Groq API when Ollama has no models available."""
    global _last_invocation_error
    _last_invocation_error["groq"] = None

    api_key = get_groq_api_key()
    if not api_key:
        return None, None

    model = get_groq_fallback_model()
    try:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 1024
        }).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "User-Agent": "RAG-Chatbot"
            }
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"].strip()
            if content:
                print(f"[Groq] Response via {model}")
                return content, None
            return None, "Empty response from Groq."
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")
        if e.code == 401:
            err = "Groq authentication failed (401 Unauthorized): invalid GROQ_API_KEY."
        elif e.code == 429:
            err = "Groq rate limit exceeded (429 Too Many Requests)."
        else:
            err = f"Groq HTTP error {e.code}: {body[:200]}"
        print(f"[Groq] {err}")
        _last_invocation_error["groq"] = err
        return None, err
    except Exception as e:
        err = f"Groq error: {str(e)}"
        print(f"[Groq] {err}")
        _last_invocation_error["groq"] = err
        return None, err


# ---------------------------------------------------------------------------

# FIX 3: Verification set and two-step rewrite fallback for Tanglish
_TANGLISH_PROOF_WORDS = (THANGLISH_KEYWORDS - {"bro", "machan", "machi", "thala"}) | {
    "aama", "aamam", "illa", "illai", "irukku", "iruku", "irukkum",
    "kedaikkum", "kidaikkum", "kedaikuma", "kidaikuma", "venuma",
    "solren", "solranga", "panren", "pannuvom", "kulla", "mattum",
    "romba", "konjam", "edhu", "idhu", "adhu", "ithu", "athu",
    "idhula", "adhula", "dhan", "thaan", "varum", "irundha", "kooda",
    "engal", "kitta", "kelunga", "panni", "thara", "oda", "la", "kku",
    "apparam", "approm", "use pannanum", "pannirukkaanga", "kidaikkala",
}

def is_fully_english_reply(text: str) -> bool:
    """
    Returns True if text has NO genuine Tanglish markers (ignoring English-slang 'bro')
    or accidentally contains Tamil script when Tanglish (Latin letters) was requested.
    """
    if not text or not text.strip():
        return False
    if re.search(r"[\u0B80-\u0BFF]", text):
        return True
    tokens = set(re.findall(r"\b[a-zA-Z]+\b", text.lower()))
    if tokens & _TANGLISH_PROOF_WORDS:
        return False
    return True


def ensure_tanglish_reply(answer: str, detected_lang: str) -> tuple[str, bool]:
    """
    Two-step fallback for reliability (only when Tanglish is detected).
    Step 1: Generated normally from context.
    Step 2: If answer is pure English or slipped into Tamil script, rewrite into natural Tanglish.
    Controlled by LANGUAGE_RETRY in .env (default True).
    """
    if (detected_lang or "").lower() not in ("tanglish", "thanglish") or not is_language_retry_enabled() or not answer:
        return answer, False

    has_tamil_script = bool(re.search(r"[\u0B80-\u0BFF]", answer))
    if not has_tamil_script and not is_fully_english_reply(answer):
        return answer, False

    # Step 2 Rewrite call with clear few-shot examples for small models
    rewrite_prompt = (
        "Rewrite this reply into natural conversational Tanglish (spoken Tamil written using English letters ONLY, NO Tamil script). "
        "Keep product names, ingredients, numbers, and prices unchanged. "
        f"Reply only with the Tanglish text:\n{answer}"
    )
    rewrite_sys = (
        "You convert text into natural spoken Tamil written in English letters (Tanglish). "
        "NEVER output Tamil Unicode script. NEVER output pure English sentences. "
        "Keep product names, numbers, and prices exact. Output only the rewritten reply."
    )
    rewritten, _ = _invoke_ollama(rewrite_prompt, system=rewrite_sys, num_predict=max(get_num_predict(), 160))
    if rewritten and rewritten.strip():
        cleaned_rw = clean_model_output(rewritten.strip(), "thanglish")
        if cleaned_rw and not re.search(r"[\u0B80-\u0BFF]", cleaned_rw):
            return cleaned_rw, True

    return answer, False


# ---------------------------------------------------------------------------
# Main Question & Answering Pipeline
# ---------------------------------------------------------------------------

LIST_OVERVIEW_PHRASES = (
    "what do you have", "what do you offer", "what do you sell",
    "what is this about", "what is it about",
    "tell me about your shop", "tell me about this", "tell me about your store", "tell me about your business",
    "what products", "what services", "what items",
    "un ta edhu pathi details irukku", "unta edhu pathi details irukku",
    "edhu pathi details irukku", "enna details irukku",
    "enna productslam irukku", "enna productlam irukku", "enna products lam irukku",
    "vera enna products irukku", "vera enna irukku", "vera enna details",
    "indha document la enna sollirukanga", "document la enna sollirukanga", "doc la enna sollirukanga",
    "enna sollirukanga", "enna sollirukkaanga", "document summary", "summarize this",
    "இந்த document-ல் என்ன", "விளக்குங்கள்",
    "productslam", "productlam", "products lam",
    "enna irukku", "unga kita enna irukku", "unga kitta enna irukku",
    "details sollu", "enna enna",
)
LIST_OVERVIEW_WORDS = {
    "list", "types", "catalog", "catalogue", "menu", "all",
    "available", "options", "sizes", "quantities", "varieties", "overview", "summary", "summarize",
}
_OVERVIEW_FUZZY_TARGETS = (
    "what do you have", "what is this about", "tell me about your shop",
    "edhu pathi details irukku", "enna details irukku",
    "enna productslam irukku", "unga kita enna irukku", "details sollu",
    "indha document la enna sollirukanga", "vera enna products irukku",
)
_UPLOAD_ACK_EXACT = {
    "ok", "okay", "okk", "k", "kk", "done", "thanks", "thank you", "thx", "ty", "nandri",
    "uploaded", "doc uploaded", "document uploaded", "file uploaded", "upload done",
    "i have upload the doc", "i have uploaded the doc", "i uploaded the doc",
    "i have uploaded the document", "i uploaded the document", "uploaded the doc",
}


_UPLOAD_ACK_WORDS = {
    "ok", "okay", "okk", "k", "kk", "done", "thanks", "thank", "you", "thx", "ty", "nandri",
    "uploaded", "upload", "got", "it", "alright", "fine", "cool", "sure", "seri", "doc", "document",
}


def is_upload_ack_message(query: str) -> bool:
    """Disabled for chat messages; upload acknowledgements are shown only by the UI upload action."""
    return False


def postcheck_overview_reply(text: str, lang: str = "English") -> str:
    """
    Clean overview replies without an extra LLM call:
    remove '|' table parts and cut at the last complete sentence.
    Falls back to a fixed short overview if nothing usable remains.
    """
    norm_lang = (lang or "English").lower()
    if norm_lang in ("tanglish", "thanglish"):
        fallback = "Neenga upload panna document-la irukkura details pathi naan help pannuren. Edhu pathi therinjikkanum?"
    elif norm_lang == "tamil":
        fallback = "நீங்கள் upload செய்த document-ல் உள்ள தகவல்கள் பற்றி நான் உதவ முடியும். எதைப் பற்றி தெரிந்துகொள்ள வேண்டும்?"
    else:
        fallback = "I can help answer questions based on the uploaded document. What would you like to know?"

    if not text or not text.strip():
        return fallback

    cleaned = text.strip()
    needs_clean = (cleaned.count("|") >= 2) or not re.search(r"[.?!\u0964]$", cleaned)
    if not needs_clean:
        return cleaned

    if "|" in cleaned:
        kept_lines = [ln for ln in cleaned.splitlines() if "|" not in ln]
        cleaned = "\n".join(kept_lines).strip()
        if "|" in cleaned:
            cleaned = re.sub(r"[^.!?\n]*\|[^.!?\n]*", "", cleaned).strip()

    if cleaned and not re.search(r"[.?!\u0964]$", cleaned):
        m = list(re.finditer(r"[.?!\u0964]", cleaned))
        if m:
            cleaned = cleaned[: m[-1].end()].strip()
        else:
            cleaned = ""

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < 15:
        return fallback
    return cleaned


def get_upload_ack_reply(query: str) -> str:
    """Short friendly acknowledgement in English or Tanglish without retrieval or fallback."""
    lang_label = detect_reply_language(query)
    q_low = (query or "").lower()
    if lang_label in ("Tanglish", "Tamil") or any(w in q_low for w in ("nandri", "panniten", "aachu", "ayiduchu", "seri")):
        return "Document vandhuduchu. Edhu venum nalum kelunga."
    return "Document received. You can ask me anything about it."


def is_list_or_overview_question(query: str, history: list[dict] | None = None) -> bool:
    """Detect list or overview intent using English/Tamil/Tanglish phrases, keywords, and fuzzy matching."""
    if not query or not query.strip():
        return False
    q_lower = re.sub(r"\s+", " ", query.strip().lower())
    if is_about_question(q_lower):
        return True
    if any(phrase in q_lower for phrase in LIST_OVERVIEW_PHRASES):
        return True
    # "explain pannu" / "clear ah explain pannu" is overview when about the document or with no prior topic
    if re.search(r"\bexplain\s+(pannu|pannunga|panu|panunga)\b", q_lower):
        if any(k in q_lower for k in ("document", "doc", "pdf")) or not history:
            return True
    words = re.findall(r"\b[a-zA-Z0-9]+\b", q_lower)
    word_set = set(words)
    if word_set & LIST_OVERVIEW_WORDS:
        return True
    # Small-typo fuzzy matching on overview words/phrases
    for w in words:
        if len(w) >= 6 and difflib.get_close_matches(w, ["productslam", "productlam", "products", "catalog", "catalogue", "overview", "varieties"], n=1, cutoff=0.80):
            return True
    for target in _OVERVIEW_FUZZY_TARGETS:
        if difflib.SequenceMatcher(None, q_lower, target).ratio() >= 0.80:
            return True
    return False


def resolve_active_document(selected_doc: str | None = None) -> str | None:
    """Return the active document filename: explicit selection if valid, else most recently uploaded."""
    if selected_doc:
        clean_sel = os.path.basename(selected_doc)
        if clean_sel in _store.file_registry:
            return clean_sel
    if _store.last_uploaded_doc and _store.last_uploaded_doc in _store.file_registry:
        return _store.last_uploaded_doc
    if _store.file_registry:
        return list(_store.file_registry.keys())[-1]
    return None


def get_overview_chunks(active_doc: str | None = None, top_k: int = 4) -> list[DocChunk]:
    """Retrieve chunks from the beginning of the active document (title, about, key catalog items)."""
    candidates = _store.chunks
    if active_doc:
        candidates = [c for c in candidates if c.source == active_doc]
    if not candidates:
        return []
    opening = candidates[:2]
    catalog = [c for c in candidates[2:] if "Columns:" in (c.text or "")]
    # Take first several catalog rows directly from the top of the catalog plus diverse picks
    sampled_catalog = catalog[:5]
    combined: list[DocChunk] = []
    seen = set()
    limit = max(top_k + 3, 7)
    for c in opening + sampled_catalog + candidates:
        cid = (c.source, c.page, c.text)
        if cid not in seen:
            seen.add(cid)
            combined.append(c)
        if len(combined) >= limit:
            break
    for c in combined:
        print(f"[Retrieval Overview] Chunk: {c.source} (page {c.page + 1}) | score=1.0000", flush=True)
    return combined


def format_overview_chunks(chunks: list, max_total_chars: int = 2400) -> str:
    """Compact overview context deduplicating repeated table headers so diverse items + prices fit cleanly."""
    parts = []
    seen_headers = set()
    total_len = 0
    for c in chunks:
        lines = (c.text or "").splitlines()
        cleaned_lines = []
        for ln in lines:
            s = ln.strip()
            if s.startswith("Section:") or s.startswith("Columns:"):
                if s in seen_headers:
                    continue
                seen_headers.add(s)
            cleaned_lines.append(ln)
        body = "\n".join(cleaned_lines).strip()[:750]
        if not body:
            continue
        if not parts:
            part = f"[Source: {c.source} | Page: {c.page + 1}]\n{body}"
        else:
            part = body
        if total_len + len(part) > max_total_chars:
            break
        parts.append(part)
        total_len += len(part)
    return "\n\n".join(parts)


def check_number_groundedness(reply: str, context_text: str) -> tuple[bool, list[str]]:
    """
    Verify without an extra LLM call that every number (price, size, quantity)
    in the reply exists in the retrieved context text.
    """
    if not reply or not reply.strip():
        return True, []
    # Ignore ordered bullet markers at line starts like "1. Cotton Saree" or "1. **Step**"
    reply_for_check = re.sub(r"(?m)^\s*\d+\.\s+(?=\S)", "", reply)
    num_pat = r"(?<![A-Za-z])\d+(?:,\d{3})*(?:\.\d+)?|(?<![A-Za-z])\d+(?:\.\d+)?"
    reply_nums = re.findall(num_pat, reply_for_check)
    if not reply_nums:
        return True, []
    ctx_nums = re.findall(num_pat, context_text or "")
    ctx_norm = set()
    for cn in ctx_nums:
        stripped = cn.replace(",", "")
        ctx_norm.add(stripped)
        if "." in stripped:
            try:
                fval = float(stripped)
                if fval.is_integer():
                    ctx_norm.add(str(int(fval)))
            except ValueError:
                pass
    unverified = []
    for rn in reply_nums:
        rn_stripped = rn.replace(",", "")
        if rn_stripped in ctx_norm:
            continue
        matched_float = False
        if "." in rn_stripped:
            try:
                fval = float(rn_stripped)
                if fval.is_integer() and str(int(fval)) in ctx_norm:
                    matched_float = True
            except ValueError:
                pass
        if not matched_float:
            unverified.append(rn)
    return (len(unverified) == 0), unverified


_REFERENTIAL_PRONOUN_RE = re.compile(
    r"(\b(adhu|athu|adha|atha|adhula|athula|adhoda|athoda|idhu|ithu|idha|itha|idhula|ithula|idhoda|ithoda|it|its|that|this product)\b|அது|அதை|அதில்|இது|இதை)",
    re.IGNORECASE,
)


def _is_referential_followup(question: str) -> bool:
    """Detect follow-up questions that refer to a previous subject via pronouns (e.g. 'adhu epdi use pannanum?')."""
    q = (question or "").strip()
    if not q:
        return False
    topic_tokens = DocumentStore._extract_topic_tokens(q)
    if not topic_tokens and len(q.split()) < 7:
        return True
    if _REFERENTIAL_PRONOUN_RE.search(q) and len(topic_tokens) <= 1:
        return True
    return False


def build_retrieval_query(question: str, history: list[dict] | None = None) -> str:
    """
    For short or referential follow-up questions (e.g. 'adhu epdi use pannanum?', 'how much?', 'price?'),
    prepend the previous user turn from history so retrieval finds the right subject.
    Standalone questions with their own specific topic keep their query clean.
    """
    q_clean = (question or "").strip()
    if is_list_or_overview_question(q_clean, history=history) and len(q_clean.split()) <= 5:
        return f"{q_clean} products items services menu catalog"
    if _is_referential_followup(q_clean) and isinstance(history, list) and history:
        for turn in reversed(history):
            if isinstance(turn, dict) and turn.get("role") == "user":
                prev_q = str(turn.get("content") or "").strip()
                if prev_q and prev_q.lower() != q_clean.lower():
                    return f"{prev_q} {q_clean}"
    return q_clean


def select_list_chunks(chunks: list[DocChunk], top_k: int) -> list[DocChunk]:
    """For list/overview queries, prefer table/row chunks ('Columns:') and intro chunks over disclaimers."""
    if not chunks:
        return []
    preferred = [c for c in chunks if "Columns:" in c.text]
    others = [c for c in chunks if "Columns:" not in c.text]
    return (preferred + others)[:top_k]


def format_context_chunks(chunks: list, max_total_chars: int = 1200) -> str:
    """Format retrieved chunks concisely for fast CPU prompt evaluation: max 500 chars per chunk."""
    parts = []
    total_len = 0
    for c in chunks:
        chunk_body = (c.text or "")[:500]
        part = f"[Source: {c.source} | Page: {c.page + 1}]\n{chunk_body}"
        parts.append(part)
        total_len += len(part)
        if total_len >= max_total_chars:
            break
    return "\n\n---\n\n".join(parts)[:max_total_chars]


def _normalize_reply_lang_label(lang: str | None) -> str:
    norm = (lang or "English").strip().lower()
    if norm in ("tanglish", "thanglish"):
        return "Tanglish"
    if norm == "tamil":
        return "Tamil"
    return "English"


def build_prompt_with_context(
    question: str,
    context_text: str,
    lang: str,
    history: list[dict] | None = None
) -> str:
    """
    Constructs prompt with context, optional follow-up history, original question, and trailing language instruction.
    Places language and strict grounding instructions at the END for maximum compliance.
    """
    history_str = ""
    is_followup = _is_referential_followup(question)
    if isinstance(history, list) and history and is_followup:
        recent_turns = history[-2:]
        lines = []
        for turn in recent_turns:
            if not isinstance(turn, dict):
                continue
            role = "Customer" if turn.get("role") == "user" else "Assistant"
            c = str(turn.get("content") or "").replace("\n", " ").strip()
            c = c[:180]
            if c:
                lines.append(f"{role}: {c}")
        if lines:
            history_str = "Recent Chat:\n" + "\n".join(lines) + "\n\n"

    reply_lang = _normalize_reply_lang_label(lang) if lang else detect_reply_language(question, history=history)
    is_list_q = is_list_or_overview_question(question, history=history)
    missing_phrase = get_missing_info_response("", reply_lang)

    if reply_lang == "Tanglish":
        if is_list_q:
            trailing_instruction = (
                "Verified Context-la irukkura key details, products, prices-a '- ' bullets-la short-a Tanglish-la sollunga. "
                "Context-la illadha details ethuvum guess pannadhinga. Write ONLY in Tanglish (English letters), NO Tamil script, NO '|' symbols."
            )
        else:
            trailing_instruction = (
                "Customer Question-kku 1-2 short natural Tanglish sentences-la direct-a answer pannunga "
                "(example: '<Product> price ₹250 bro.' or 'Indha <Product>-la ... ingredients use pannirukkaanga.'). "
                f"Context-la indha answer illa-na, strictly reply: '{missing_phrase}' "
                "NEVER write English sentences. NEVER output Tamil script."
            )
    elif reply_lang == "Tamil":
        if is_list_q:
            trailing_instruction = (
                "Verified Context-ல் உள்ள முக்கிய விவரங்கள் மற்றும் பொருட்களை சுருக்கமாக இயல்பான தமிழ் எழுத்தில் கூறவும். "
                f"தகவல் இல்லையென்றால் '{missing_phrase}' என்று மட்டும் கூறவும்."
            )
        else:
            trailing_instruction = (
                "Verified Context-ல் உள்ள தகவல்களை மட்டுமே பயன்படுத்தி, இயல்பான தமிழ் எழுத்தில் (Tamil script) நேரடியாக 1-3 வாக்கியங்களில் பதில் கூறுங்கள். "
                "பொருட்களின் பெயர்கள், விலைகள் மற்றும் எண்களை மாற்றாமல் எழுதவும். English மொழிபெயர்ப்பு சேர்க்க வேண்டாம். "
                f"கேட்கப்பட்ட தகவல் Verified Context-ல் இல்லையென்றால், '{missing_phrase}' என்று மட்டும் பதில் கூறவும்."
            )
    else:
        if is_list_q:
            trailing_instruction = (
                "Summarize the uploaded document clearly using ONLY facts from the Verified Context above, "
                "using '- ' bullets for key items and exact prices/details. Do not invent any facts."
            )
        else:
            trailing_instruction = (
                "Answer ONLY the Customer Question directly in clear English using ONLY facts explicitly stated in the Verified Context above. "
                "Give exact prices, ingredients, or documented steps concisely. "
                f"If the asked detail is not in the Verified Context, reply ONLY: '{missing_phrase}'"
            )

    return (
        f"{history_str}"
        f"Verified Context:\n{context_text}\n\n"
        f"Customer Question: {question}\n\n"
        f"{trailing_instruction}"
    )


def is_general_conversation(query: str) -> bool:
    """Check if query is general conversational chat rather than a business/document question."""
    is_st, _, _ = classify_smalltalk(query)
    if is_st:
        return True
    return not is_business_question(query)


def build_conversational_prompt(question: str, lang: str, history: list[dict] | None = None) -> str:
    """Constructs conversational prompt with trailing language instruction at the end."""
    history_str = ""
    if isinstance(history, list) and history:
        recent_turns = history[-2:]
        lines = []
        for turn in recent_turns:
            if not isinstance(turn, dict):
                continue
            role = "Customer" if turn.get("role") == "user" else "Assistant"
            c = str(turn.get("content") or "").replace("\n", " ").strip()
            c = c[:150]
            if c:
                lines.append(f"{role}: {c}")
        if lines:
            history_str = "Recent Chat:\n" + "\n".join(lines) + "\n\n"

    reply_lang = _normalize_reply_lang_label(lang) if lang else detect_reply_language(question, history=history)

    if reply_lang == "Tanglish":
        trailing_instruction = (
            "Write the answer ONLY in natural Tanglish (spoken Tamil written in English letters, "
            "for example: 'Naan nalla irukken bro, enna help venum?'). "
            "Do NOT write pure English sentences and do NOT output Tamil script."
        )
    elif reply_lang == "Tamil":
        trailing_instruction = "Answer helpfully and concisely in natural Tamil script only."
    else:
        trailing_instruction = "Answer helpfully and concisely in English."

    return (
        f"{history_str}"
        f"Customer Question: {question}\n\n"
        f"{trailing_instruction}"
    )

# CHANGE 3: Model Warmup (Runs ONCE at server startup)
# ---------------------------------------------------------------------------

def warmup_models():
    """Warms up the configured embedding and generation models once at startup with a dummy prompt."""
    print(f"[Startup] Warming up AI models in RAM (keep_alive={get_keep_alive()})...")
    t0 = time.perf_counter()
    # 1. Warm up embedding model
    try:
        generate_embeddings(["warmup"])
    except Exception as e:
        print(f"[Startup Warning] Embedding warmup notice: {e}")

    # 2. Warm up generation model
    try:
        base_url = get_ollama_base_url()
        status = check_ollama_status()
        if status["online"] and status["models"]:
            model, _ = get_active_model(status)
            url = f"{base_url}/api/generate"
            payload = {
                "model": model,
                "prompt": "hi",
                "stream": False,
                "keep_alive": get_keep_alive(),
                "options": {
                    "num_ctx": get_num_ctx(),
                    "num_predict": 1,
                    "temperature": get_temperature()
                }
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=get_ollama_timeout()) as resp:
                resp.read()
            print(f"[Startup] Models successfully warmed up in {time.perf_counter() - t0:.2f}s (RAM keep_alive={get_keep_alive()}).")
    except Exception as e:
        print(f"[Startup Warning] Model warmup notice: {e}")
    active_m, _ = get_active_model()
    print(f"Chat model: {active_m or get_configured_model() or 'none'} | Embedding model: {get_embedding_model_name() or 'none'} | Ollama URL: {get_ollama_base_url()}", flush=True)


# ---------------------------------------------------------------------------
# CHANGES 1, 2, & 3: Main ask_question Pipeline
# ---------------------------------------------------------------------------

def _safe_log_str(s: str) -> str:
    """Safe ASCII string for Windows console logging without UnicodeEncodeError."""
    return s.encode("ascii", errors="backslashreplace").decode("ascii")


def _is_explicit_escalation_query(query: str) -> bool:
    """Detect explicit customer requests to speak with or complain to the owner."""
    q = (query or "").lower()
    return bool(re.search(
        r"\b(complaint|refund|owner|manager|support|contact|call me|talk to|speak to|escalate)\b",
        q
    ))


def _log_perf(route_tag: str, t_start: float, lang_ms: float = 0.0, prompt_ms: float = 0.0, ttft_s: float | None = None):
    """Internal development performance diagnostics (console only, never sent to users)."""
    total_s = time.perf_counter() - t_start
    ttft_str = f" | ttft={ttft_s:.2f}s" if ttft_s is not None else ""
    print(
        f"[PERF] route={route_tag} | lang_norm={lang_ms:.1f}ms | embed={_last_perf_metrics['embed_ms']:.1f}ms "
        f"| chroma={_last_perf_metrics['chroma_ms']:.1f}ms | prompt={prompt_ms:.1f}ms "
        f"| ollama_load={_last_perf_metrics['load_s']:.2f}s | p_eval={_last_perf_metrics['prompt_eval_s']:.2f}s "
        f"({_last_perf_metrics['prompt_tokens']}tok) | gen={_last_perf_metrics['eval_s']:.2f}s "
        f"({_last_perf_metrics['eval_tokens']}tok){ttft_str} | total={total_s:.2f}s",
        flush=True,
    )


def ask_question(
    question: str,
    history: list[dict] | None = None,
    mode: str = "auto",
    selected_doc: str | None = None
) -> dict:
    """
    Optimized RAG & Direct Response Pipeline with strict single-doc isolation,
    upload-ack detection, overview summary routing, groundedness check, and route logging.
    """
    t_start = time.perf_counter()
    try:
        q = (question or "").strip()
        if not q:
            return {"answer": "Please enter a valid question.", "sources": [], "mode": "direct", "escalate": False}

        active_doc = resolve_active_document(selected_doc)
        doc_key = active_doc or ""
        raw_history = history if isinstance(history, list) else get_conversation_history()
        active_history = raw_history[-2:] if isinstance(raw_history, list) and raw_history else []

        # 1. Instant Greeting Check at the VERY START
        greeting_reply = get_greeting_reply(q)
        if greeting_reply:
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] greeting | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            res = {"answer": greeting_reply, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, res, doc_key=doc_key)
            add_conversation_turn(q, greeting_reply, detect_language_style(q, history=active_history))
            return res

        # 2. Closers & small talk handled without LLM or retrieval (uncached for natural variations)
        lang = detect_language_style(q, history=active_history)
        detected_lang = detect_reply_language(q, history=active_history)
        is_st, st_reply, st_cat = classify_smalltalk(q)
        if is_st:
            res = {"answer": st_reply, "sources": [], "mode": "direct", "escalate": False}
            add_conversation_turn(q, st_reply, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] {st_cat or 'smalltalk'} | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            return res

        # 3. In-memory cache check (< 1 ms)
        cached = get_cached_response(q, doc_key=doc_key)
        if cached is not None:
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] {cached.get('route', 'rag-answer')} (cache) | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            return cached

        chunk_count = _store.count()

        # 4. Identity check (only when no document is active / direct mode, otherwise route to overview)
        if is_identity_question(q) and (chunk_count == 0 or mode == "direct" or not is_about_question(q)):
            resp = get_identity_response(lang)
            res = {"answer": resp, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, res, doc_key=doc_key)
            add_conversation_turn(q, resp, lang)
            print(f"[ROUTE] greeting (identity) | Query: '{_safe_log_str(q)}'", flush=True)
            return res

        # Verify document is genuinely indexed in ChromaDB (or unit test store) before RAG retrieval
        if chunk_count > 0 and active_doc and mode != "direct":
            doc_verified, _ = _store.verify_document_indexed(active_doc)
            if not doc_verified:
                err_reply = get_retrieval_error_response(detected_lang)
                print(f"[ROUTE] fallback (ChromaDB index unverified for '{active_doc}')", flush=True)
                return {"answer": err_reply, "sources": [], "mode": "rag", "escalate": False}

        # 5. Overview / List question -> retrieve from beginning + catalog chunks of active doc
        if is_list_or_overview_question(q, history=active_history) and chunk_count > 0 and mode != "direct":
            top_k_list = get_top_k_list()
            t_ret_start = time.perf_counter()
            overview_chunks = get_overview_chunks(active_doc, top_k=top_k_list)
            t_retrieve = time.perf_counter() - t_ret_start
            if overview_chunks:
                sources = []
                for c in overview_chunks:
                    page_str = f" (page {c.page + 1})" if isinstance(c.page, int) and c.page >= 0 else ""
                    label = f"{c.source}{page_str}"
                    if label not in sources:
                        sources.append(label)
                context_text = format_overview_chunks(overview_chunks, max_total_chars=2400)
                sys_prompt = get_slm_rag_prompt(detected_lang, is_list=True)
                prompt = build_prompt_with_context(q, context_text, detected_lang, history=None)
                t_gen_start = time.perf_counter()
                ans, _ = _invoke_ollama(prompt, system=sys_prompt, num_predict=get_num_predict_list())
                ans, _ = ensure_tanglish_reply(ans, detected_lang)
                t_gen = time.perf_counter() - t_gen_start
                if ans:
                    cleaned = clean_model_output(ans, detected_lang)
                    cleaned = postcheck_overview_reply(cleaned, detected_lang)
                    route_tag = "overview"
                    res = {"answer": cleaned, "sources": sources, "mode": "rag", "escalate": False}
                    set_cached_response(q, {**res, "route": route_tag}, doc_key=doc_key)
                    add_conversation_turn(q, cleaned, lang)
                    t_total = time.perf_counter() - t_start
                    print(f"[ROUTE] {route_tag} | Query: '{_safe_log_str(q)}' | Lang: {detected_lang} | Retrieval: {t_retrieve:.2f}s | Gen: {t_gen:.2f}s | Total: {t_total:.2f}s", flush=True)
                    return res

        sim_threshold = get_similarity_threshold()
        top_k = get_top_k()
        num_predict_val = get_num_predict()
        retrieval_query = build_retrieval_query(q, history=active_history)
        is_biz = is_business_question(q)

        t_ret_start = time.perf_counter()
        relevant_chunks = []
        best_score = 0.0
        retrieval_err = None

        if chunk_count > 0 and mode != "direct":
            relevant_chunks, best_score, retrieval_err = _store.search_with_status(
                retrieval_query, k=top_k, threshold=sim_threshold, history=active_history, source_filter=active_doc
            )
        t_retrieve = time.perf_counter() - t_ret_start

        if retrieval_err:
            err_reply = get_retrieval_error_response(detected_lang)
            print(f"[ROUTE] fallback (retrieval error) | Query: '{_safe_log_str(q)}'", flush=True)
            return {"answer": err_reply, "sources": [], "mode": "rag", "escalate": False}

        if mode == "direct":
            is_rag_candidate = False
        elif mode == "rag":
            is_rag_candidate = True
        else:
            is_rag_candidate = (chunk_count > 0)

        # Case A: Score above threshold -> RAG answer strictly from active document chunks
        if is_rag_candidate and relevant_chunks and best_score >= sim_threshold:
            sources = []
            for c in relevant_chunks:
                page_str = f" (page {c.page + 1})" if isinstance(c.page, int) and c.page >= 0 else ""
                source_label = f"{c.source}{page_str}"
                if source_label not in sources:
                    sources.append(source_label)

            t_prompt_start = time.perf_counter()
            context_text = format_context_chunks(relevant_chunks, max_total_chars=1200)
            sys_prompt = get_slm_rag_prompt(detected_lang, is_list=False)
            prompt = build_prompt_with_context(q, context_text, detected_lang, history=active_history)
            prompt_ms = (time.perf_counter() - t_prompt_start) * 1000.0

            t_gen_start = time.perf_counter()
            ollama_answer, ollama_err = _invoke_ollama(prompt, system=sys_prompt, num_predict=num_predict_val)
            ollama_answer, retried = ensure_tanglish_reply(ollama_answer, detected_lang)
            t_gen = time.perf_counter() - t_gen_start
            print(f"[LANGUAGE] Query: '{_safe_log_str(q)}' | Detected: {detected_lang} | Step 2 Retry: {retried}", flush=True)

            if ollama_answer:
                cleaned = clean_model_output(ollama_answer, detected_lang)
                ok_num, bad_nums = check_number_groundedness(cleaned, context_text)
                route_tag = "rag-answer"
                out_sources = sources
                low_ans = cleaned.lower()
                if not ok_num:
                    print(f"[GROUNDEDNESS FAIL] Unverified numbers {bad_nums} -> replacing with missing info", flush=True)
                    cleaned = get_missing_info_response(q, detected_lang)
                    route_tag = "fallback"
                    out_sources = []
                elif any(m in low_ans for m in ("not available", "couldn't find", "could not find", "la illa", "kidaikkala", "கிடைக்கவில்லை")):
                    route_tag = "fallback"
                    out_sources = []
                res = {"answer": cleaned, "sources": out_sources, "mode": "rag", "escalate": False}
                set_cached_response(q, {**res, "route": route_tag}, doc_key=doc_key)
                add_conversation_turn(q, cleaned, lang)
                _log_perf(route_tag, t_start, prompt_ms=prompt_ms)
                return res

            groq_ans, _ = _invoke_groq(f"System: {sys_prompt}\n\n{prompt}")
            if groq_ans:
                cleaned = clean_model_output(groq_ans, detected_lang)
                ok_num, bad_nums = check_number_groundedness(cleaned, context_text)
                route_tag = "rag-answer"
                out_sources = sources
                if not ok_num:
                    cleaned = get_missing_info_response(q, detected_lang)
                    route_tag = "fallback"
                    out_sources = []
                res = {"answer": cleaned, "sources": out_sources, "mode": "rag", "escalate": False}
                set_cached_response(q, {**res, "route": route_tag}, doc_key=doc_key)
                add_conversation_turn(q, cleaned, lang)
                print(f"[ROUTE] {route_tag} (groq) | Query: '{_safe_log_str(q)}'", flush=True)
                return res

        # Case B: Below threshold -> fallback for document/business queries against indexed docs; escalation otherwise
        if _is_explicit_escalation_query(q) or (is_biz and chunk_count == 0):
            escalate_msg = get_escalation_response(detected_lang)
            res = {"answer": escalate_msg, "sources": [], "mode": "rag", "escalate": True}
            set_cached_response(q, {**res, "route": "escalation"}, doc_key=doc_key)
            add_conversation_turn(q, escalate_msg, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] escalation | Query: '{_safe_log_str(q)}' | Retrieval: {t_retrieve:.2f}s | Total: {t_total:.2f}s | Score: {best_score:.3f} < {sim_threshold}", flush=True)
            return res

        if (is_biz and chunk_count > 0) or mode == "rag":
            missing_reply = get_missing_info_response(q, detected_lang)
            res = {"answer": missing_reply, "sources": [], "mode": "rag", "escalate": False}
            set_cached_response(q, {**res, "route": "fallback"}, doc_key=doc_key)
            add_conversation_turn(q, missing_reply, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] fallback | Query: '{_safe_log_str(q)}' | Retrieval: {t_retrieve:.2f}s | Total: {t_total:.2f}s | Score: {best_score:.3f} < {sim_threshold}", flush=True)
            return res

        # Case C: General question (not business/document) -> Direct model answer
        conv_prompt = build_conversational_prompt(q, detected_lang, history=active_history)
        conv_sys = get_slm_conversational_prompt(detected_lang)

        t_gen_start = time.perf_counter()
        ollama_ans, ollama_err = _invoke_ollama(conv_prompt, system=conv_sys)
        ollama_ans, retried = ensure_tanglish_reply(ollama_ans, detected_lang)
        t_gen = time.perf_counter() - t_gen_start
        print(f"[LANGUAGE] Query: '{_safe_log_str(q)}' | Detected: {detected_lang} | Step 2 Retry: {retried}", flush=True)

        if ollama_ans:
            cleaned = clean_model_output(ollama_ans, detected_lang)
            res = {"answer": cleaned, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, {**res, "route": "rag-answer"}, doc_key=doc_key)
            add_conversation_turn(q, cleaned, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] rag-answer (direct) | Query: '{_safe_log_str(q)}' | Retrieval: {t_retrieve:.2f}s | Gen: {t_gen:.2f}s | Total: {t_total:.2f}s", flush=True)
            return res

        groq_ans, _ = _invoke_groq(f"System: {conv_sys}\n\n{conv_prompt}")
        if groq_ans:
            cleaned = clean_model_output(groq_ans, detected_lang)
            res = {"answer": cleaned, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, {**res, "route": "rag-answer"}, doc_key=doc_key)
            add_conversation_turn(q, cleaned, lang)
            return res

        print(f"[ROUTE] fallback (no llm response) | Query: '{_safe_log_str(q)}'", flush=True)
        return {"answer": get_missing_info_response(q, detected_lang), "sources": [], "mode": "direct", "escalate": False}
    except Exception as e:
        print(f"[Chat Error] ask_question unhandled exception: {e}", flush=True)
        traceback.print_exc()
        return {
            "answer": "Sorry, a temporary error occurred while processing your question. Please try again.",
            "sources": [],
            "mode": "direct",
            "escalate": False,
        }


# ---------------------------------------------------------------------------
# Streaming Pipeline (Server-Sent Events)
# ---------------------------------------------------------------------------

def stream_ask_question(
    question: str,
    history: list[dict] | None = None,
    mode: str = "auto",
    selected_doc: str | None = None
):
    """
    Generator yielding Server-Sent Events (SSE) for streaming responses.
    Uses identical language detection, retrieval, ChromaDB verification,
    prompting, Tanglish verification, and groundedness checks as ask_question().
    """
    t_start = time.perf_counter()
    try:
        q = (question or "").strip()
        if not q:
            yield f"data: {json.dumps({'error': 'Please enter a valid question.'}, ensure_ascii=False)}\n\n"
            return

        active_doc = resolve_active_document(selected_doc)
        doc_key = active_doc or ""
        raw_history = history if isinstance(history, list) else get_conversation_history()
        active_history = raw_history[-2:] if isinstance(raw_history, list) and raw_history else []

        # 1. Instant Greeting Check at the VERY START
        greeting_reply = get_greeting_reply(q)
        if greeting_reply:
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] greeting | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            res = {"answer": greeting_reply, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, {**res, "route": "greeting"}, doc_key=doc_key)
            add_conversation_turn(q, greeting_reply, detect_language_style(q, history=active_history))
            yield f"data: {json.dumps({'token': greeting_reply}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        # 2. Closers & instant small talk (uncached for natural variations)
        lang = detect_language_style(q, history=active_history)
        detected_lang = detect_reply_language(q, history=active_history)
        is_st, st_reply, st_cat = classify_smalltalk(q)
        if is_st:
            add_conversation_turn(q, st_reply, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] {st_cat or 'smalltalk'} | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            yield f"data: {json.dumps({'token': st_reply}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        # 3. In-memory cache check
        cached = get_cached_response(q, doc_key=doc_key)
        if cached is not None:
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] {cached.get('route', 'rag-answer')} (cache) | Query: '{_safe_log_str(q)}' | Total: {t_total*1000:.1f}ms", flush=True)
            yield f"data: {json.dumps({'token': cached.get('answer', '')}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': cached.get('sources', []), 'mode': cached.get('mode', 'direct'), 'escalate': cached.get('escalate', False)}, ensure_ascii=False)}\n\n"
            return

        chunk_count = _store.count()

        # 4. Identity check (only when no document is active / direct mode, otherwise route to overview)
        if is_identity_question(q) and (chunk_count == 0 or mode == "direct" or not is_about_question(q)):
            resp = get_identity_response(lang)
            res = {"answer": resp, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, {**res, "route": "greeting"}, doc_key=doc_key)
            add_conversation_turn(q, resp, lang)
            print(f"[ROUTE] greeting (identity) | Query: '{_safe_log_str(q)}'", flush=True)
            yield f"data: {json.dumps({'token': resp}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        # Verify document is genuinely indexed in ChromaDB (or unit test store) before RAG retrieval
        if chunk_count > 0 and active_doc and mode != "direct":
            doc_verified, _ = _store.verify_document_indexed(active_doc)
            if not doc_verified:
                err_msg = get_retrieval_error_response(detected_lang)
                print(f"[ROUTE] fallback (ChromaDB index unverified for '{active_doc}')", flush=True)
                yield f"data: {json.dumps({'token': err_msg}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
                return

        # 5. Overview / List question -> retrieve opening + catalog chunks from active doc
        if is_list_or_overview_question(q, history=active_history) and chunk_count > 0 and mode != "direct":
            top_k_list = get_top_k_list()
            t_ret_start = time.perf_counter()
            overview_chunks = get_overview_chunks(active_doc, top_k=top_k_list)
            t_retrieve = time.perf_counter() - t_ret_start
            if overview_chunks:
                sources = []
                for c in overview_chunks:
                    page_str = f" (page {c.page + 1})" if isinstance(c.page, int) and c.page >= 0 else ""
                    label = f"{c.source}{page_str}"
                    if label not in sources:
                        sources.append(label)
                context_text = format_overview_chunks(overview_chunks, max_total_chars=1500)
                sys_prompt = get_slm_rag_prompt(detected_lang, is_list=True)
                prompt = build_prompt_with_context(q, context_text, detected_lang, history=None)

                accumulated = []
                t_gen_start = time.perf_counter()
                t_first_token = None
                stream_err = None
                try:
                    for token in _stream_ollama(prompt, system=sys_prompt, num_predict=get_num_predict_list()):
                        if t_first_token is None:
                            t_first_token = time.perf_counter() - t_gen_start
                        accumulated.append(token)
                        yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
                except Exception as e:
                    stream_err = e
                    print(f"[Ollama Stream Error] Overview stream error: {e}", flush=True)
                    traceback.print_exc()

                raw_ans = "".join(accumulated).strip()
                full_ans, _ = ensure_tanglish_reply(raw_ans, detected_lang)
                full_ans = clean_model_output(full_ans, detected_lang)
                if full_ans:
                    full_ans, retried = ensure_tanglish_reply(full_ans, detected_lang)
                    print(f"[LANGUAGE] Overview Query: '{_safe_log_str(q)}' | Detected: {detected_lang} | Step 2 Retry: {retried}", flush=True)
                    full_ans = postcheck_overview_reply(full_ans, detected_lang)
                    if full_ans != raw_ans:
                        yield f"data: {json.dumps({'replace': full_ans}, ensure_ascii=False)}\n\n"
                    route_tag = "overview"
                    res = {"answer": full_ans, "sources": sources, "mode": "rag", "escalate": False}
                    set_cached_response(q, {**res, "route": route_tag}, doc_key=doc_key)
                    add_conversation_turn(q, full_ans, lang)
                    _log_perf(route_tag, t_start, ttft_s=t_first_token)
                    yield f"data: {json.dumps({'done': True, 'sources': sources, 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
                    return
                if stream_err:
                    err_reply = "Sorry, a temporary error occurred while summarizing the document. Please try again."
                    yield f"data: {json.dumps({'token': err_reply}, ensure_ascii=False)}\n\n"
                    yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
                    return

        sim_threshold = get_similarity_threshold()
        top_k = get_top_k()
        num_predict_val = get_num_predict()
        retrieval_query = build_retrieval_query(q, history=active_history)
        is_biz = is_business_question(q)

        t_ret_start = time.perf_counter()
        relevant_chunks = []
        best_score = 0.0
        retrieval_err = None

        if chunk_count > 0 and mode != "direct":
            relevant_chunks, best_score, retrieval_err = _store.search_with_status(
                retrieval_query, k=top_k, threshold=sim_threshold, history=active_history, source_filter=active_doc
            )
        t_retrieve = time.perf_counter() - t_ret_start

        if retrieval_err:
            err_msg = get_retrieval_error_response(detected_lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] fallback (retrieval error) | Query: '{_safe_log_str(q)}' | Total: {t_total:.2f}s", flush=True)
            yield f"data: {json.dumps({'token': err_msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        if mode == "direct":
            is_rag_candidate = False
        elif mode == "rag":
            is_rag_candidate = True
        else:
            is_rag_candidate = (chunk_count > 0)

        # Case A: Score above threshold -> Stream RAG answer from active document
        if is_rag_candidate and relevant_chunks and best_score >= sim_threshold:
            sources = []
            for c in relevant_chunks:
                page_str = f" (page {c.page + 1})" if isinstance(c.page, int) and c.page >= 0 else ""
                source_label = f"{c.source}{page_str}"
                if source_label not in sources:
                    sources.append(source_label)

            t_prompt_start = time.perf_counter()
            context_text = format_context_chunks(relevant_chunks, max_total_chars=1200)
            prompt = build_prompt_with_context(q, context_text, detected_lang, history=active_history)
            sys_prompt = get_slm_rag_prompt(detected_lang, is_list=False)
            prompt_ms = (time.perf_counter() - t_prompt_start) * 1000.0

            accumulated = []
            t_gen_start = time.perf_counter()
            t_first_token = None
            stream_err = None
            try:
                for token in _stream_ollama(prompt, system=sys_prompt, num_predict=num_predict_val):
                    if t_first_token is None:
                        t_first_token = time.perf_counter() - t_gen_start
                    accumulated.append(token)
                    yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
            except Exception as e:
                stream_err = e
                print(f"[Ollama Stream Error] RAG stream error: {e}", flush=True)
                traceback.print_exc()

            raw_ans = "".join(accumulated).strip()
            full_ans, retried = ensure_tanglish_reply(raw_ans, detected_lang)
            full_ans = clean_model_output(full_ans, detected_lang)
            print(f"[LANGUAGE] Query: '{_safe_log_str(q)}' | Detected: {detected_lang} | Step 2 Retry: {retried}", flush=True)

            if full_ans:
                full_ans, retried = ensure_tanglish_reply(full_ans, detected_lang)
                print(f"[LANGUAGE] Stream RAG Query: '{_safe_log_str(q)}' | Detected: {detected_lang} | Step 2 Retry: {retried}", flush=True)
                ok_num, bad_nums = check_number_groundedness(full_ans, context_text)
                route_tag = "rag-answer"
                out_sources = sources
                low_ans = full_ans.lower()
                if not ok_num:
                    print(f"[GROUNDEDNESS FAIL] Unverified numbers {bad_nums} -> replacing with missing info", flush=True)
                    full_ans = get_missing_info_response(q, detected_lang)
                    route_tag = "fallback"
                    out_sources = []
                elif any(m in low_ans for m in ("not available", "couldn't find", "could not find", "la illa", "kidaikkala", "கிடைக்கவில்லை")):
                    route_tag = "fallback"
                    out_sources = []
                if full_ans != raw_ans:
                    yield f"data: {json.dumps({'replace': full_ans}, ensure_ascii=False)}\n\n"
                res = {"answer": full_ans, "sources": out_sources, "mode": "rag", "escalate": False}
                set_cached_response(q, {**res, "route": route_tag}, doc_key=doc_key)
                add_conversation_turn(q, full_ans, lang)
                _log_perf(route_tag, t_start, prompt_ms=prompt_ms, ttft_s=t_first_token)
                yield f"data: {json.dumps({'done': True, 'sources': out_sources, 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
                return

            if stream_err:
                print(f"[Ollama] Generation failed with error: {stream_err}", flush=True)
            else:
                print("[Ollama] Generation yielded 0 tokens", flush=True)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] fallback (stream error) | Query: '{_safe_log_str(q)}' | Total: {t_total:.2f}s", flush=True)
            err_reply = "Sorry, Ollama could not generate a reply right now. Please try again."
            yield f"data: {json.dumps({'token': err_reply}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': sources, 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        # Case B: Score below threshold
        if _is_explicit_escalation_query(q) or (is_biz and chunk_count == 0):
            escalate_msg = get_escalation_response(detected_lang)
            res = {"answer": escalate_msg, "sources": [], "mode": "rag", "escalate": True}
            set_cached_response(q, {**res, "route": "escalation"}, doc_key=doc_key)
            add_conversation_turn(q, escalate_msg, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] escalation | Query: '{_safe_log_str(q)}' | Retrieval: {t_retrieve:.2f}s | Total: {t_total:.2f}s | Score: {best_score:.3f} < {sim_threshold}", flush=True)
            yield f"data: {json.dumps({'token': escalate_msg}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'rag', 'escalate': True}, ensure_ascii=False)}\n\n"
            return

        if (is_biz and chunk_count > 0) or mode == "rag":
            missing_reply = get_missing_info_response(q, detected_lang)
            res = {"answer": missing_reply, "sources": [], "mode": "rag", "escalate": False}
            set_cached_response(q, {**res, "route": "fallback"}, doc_key=doc_key)
            add_conversation_turn(q, missing_reply, lang)
            t_total = time.perf_counter() - t_start
            print(f"[ROUTE] fallback | Query: '{_safe_log_str(q)}' | Retrieval: {t_retrieve:.2f}s | Total: {t_total:.2f}s | Score: {best_score:.3f} < {sim_threshold}", flush=True)
            yield f"data: {json.dumps({'token': missing_reply}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'rag', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        # Case C: General question -> Direct model streaming
        conv_prompt = build_conversational_prompt(q, detected_lang, history=active_history)
        conv_sys = get_slm_conversational_prompt(detected_lang)

        has_streamed = False
        buffer_for_lang_check = (detected_lang == "Tanglish")
        accumulated = []
        t_gen_start = time.perf_counter()
        t_first_token = None
        stream_err = None
        try:
            for token in _stream_ollama(conv_prompt, system=conv_sys, num_predict=num_predict_val):
                if not has_streamed:
                    t_first_token = time.perf_counter() - t_gen_start
                has_streamed = True
                accumulated.append(token)
                yield f"data: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"
        except Exception as e:
            stream_err = e
            print(f"[Ollama Stream Error] Direct stream error: {e}", flush=True)
            traceback.print_exc()

        if has_streamed:
            raw_ans = "".join(accumulated).strip()
            full_ans = raw_ans
            if detected_lang == "Tanglish" and is_language_retry_enabled():
                full_ans, _ = ensure_tanglish_reply(full_ans, detected_lang)
            full_ans = clean_model_output(full_ans, detected_lang)
            if full_ans != raw_ans:
                yield f"data: {json.dumps({'replace': full_ans}, ensure_ascii=False)}\n\n"
            res = {"answer": full_ans, "sources": [], "mode": "direct", "escalate": False}
            set_cached_response(q, {**res, "route": "rag-answer"}, doc_key=doc_key)
            add_conversation_turn(q, full_ans, lang)
            _log_perf("direct", t_start, ttft_s=t_first_token)
            yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
            return

        if stream_err:
            print(f"[Ollama] Direct stream generation failed: {stream_err}", flush=True)
        else:
            print("[Ollama] Direct stream yielded 0 tokens", flush=True)
        t_total = time.perf_counter() - t_start
        print(f"[ROUTE] fallback (direct stream error) | Query: '{_safe_log_str(q)}' | Total: {t_total:.2f}s", flush=True)
        err_reply = "Sorry, Ollama could not respond right now. Please try again."
        yield f"data: {json.dumps({'token': err_reply}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
        return
    except Exception as e:
        print(f"[Chat Stream Error] Unhandled exception in stream_ask_question: {e}", flush=True)
        traceback.print_exc()
        yield f"data: {json.dumps({'token': 'Sorry, a temporary error occurred. Please try again.'}, ensure_ascii=False)}\n\n"
        yield f"data: {json.dumps({'done': True, 'sources': [], 'mode': 'direct', 'escalate': False}, ensure_ascii=False)}\n\n"
        return


def get_system_status() -> dict:
    """Return live system state, loaded documents, and Ollama connection status."""
    ollama_info = check_ollama_status()
    active_model, is_available = get_active_model(ollama_info)
    configured_model = get_configured_model()
    groq_key = get_groq_api_key()
    col = init_chroma()
    chroma_count = 0
    if col is not None:
        try:
            chroma_count = col.count()
        except Exception:
            chroma_count = 0
    return {
        "status": "ok",
        "project_name": get_project_name(),
        "project_description": get_project_description(),
        "model_type": get_model_type(),
        "mode": "rag" if _store.count() > 0 else "direct",
        "chunks_indexed": _store.count(),
        "chromadb_chunks": chroma_count,
        "files": _store.get_files(),
        "model_configured": configured_model,
        "embedding_model": get_embedding_model_name(),
        "active_model": active_model if is_available else None,
        "ollama_base_url": get_ollama_base_url(),
        "ollama_online": ollama_info["online"],
        "ollama_error": ollama_info.get("error"),
        "available_models": ollama_info["models"],
        "groq_fallback_active": bool(groq_key),
        "groq_fallback_model": get_groq_fallback_model() if groq_key else None,
        "last_error": _last_invocation_error,
        "last_detected_language": _last_detected_style
    }


def clear_all_documents() -> dict:
    """Delete all stored embeddings, indexed files, uploads, and conversation history."""
    _store.clear()
    clear_conversation_history()
    clear_query_cache()

    if os.path.exists(UPLOADS_PATH):
        for f in os.listdir(UPLOADS_PATH):
            file_path = os.path.join(UPLOADS_PATH, f)
            try:
                if os.path.isfile(file_path):
                    os.remove(file_path)
            except Exception:
                pass

    return {"message": "All documents and conversation history cleared successfully"}


def remove_document(filename: str) -> dict:
    """
    Remove a single document's chunks from ChromaDB and the store, and delete it from disk.
    Raises FileNotFoundError if the document is not found in the index.
    """
    clean_name = os.path.basename(filename)
    if clean_name not in _store.file_registry:
        raise FileNotFoundError(f"Document '{clean_name}' not found in index.")

    # Remove chunks belonging to this file from ChromaDB
    col = init_chroma()
    if col is not None:
        try:
            col.delete(where={"source": clean_name})
        except Exception as e:
            print(f"[ChromaDB] Delete warning for '{clean_name}': {e}")

    # Remove chunks belonging to this file from store
    _store.chunks = [c for c in _store.chunks if c.source != clean_name]
    del _store.file_registry[clean_name]
    if _store.last_uploaded_doc == clean_name:
        _store.last_uploaded_doc = list(_store.file_registry.keys())[-1] if _store.file_registry else None
    _store.save()
    clear_query_cache()

    # Remove file from disk
    file_path = os.path.join(UPLOADS_PATH, clean_name)
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError as e:
            print(f"[remove_document] Could not delete file from disk: {e}")

    print(f"[Store] Removed document '{clean_name}' from index.")
    return {"status": "ok", "message": f"Document '{clean_name}' removed successfully."}


def list_documents() -> list:
    """Return the list of indexed documents with filename and chunk counts."""
    return _store.get_files()

