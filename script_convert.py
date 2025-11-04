# translit_studio_streamlit.py
import io, os, re, zipfile, random, difflib, hashlib, json, time
from collections import Counter
from typing import Dict, List, Optional
from functools import lru_cache

import streamlit as st
from PIL import Image
import pytesseract
from pdf2image import convert_from_bytes
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from langdetect import detect as lang_detect
import matplotlib.pyplot as plt

# Optional libs
try:
    import openai
    OPENAI_INSTALLED = True
except Exception:
    OPENAI_INSTALLED = False

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except Exception:
    GTTS_AVAILABLE = False

# ---------------------------
# Constants & Helpers
# ---------------------------
st.set_page_config(page_title="Translit AI Studio", layout="wide")
SCRIPTRANGES = [
    ("Devanagari", (0x0900, 0x097F)),
    ("Bengali", (0x0980, 0x09FF)),
    ("Gurmukhi", (0x0A00, 0x0A7F)),
    ("Gujarati", (0x0A80, 0x0AFF)),
    ("Oriya", (0x0B00, 0x0B7F)),
    ("Tamil", (0x0B80, 0x0BFF)),
    ("Telugu", (0x0C00, 0x0C7F)),
    ("Kannada", (0x0C80, 0x0CFF)),
    ("Malayalam", (0x0D00, 0x0D7F)),
    ("Latin", (0x0000, 0x007F)),
    ("Arabic", (0x0600, 0x06FF)),
    ("Hebrew", (0x0590, 0x05FF)),
]
SANSCRIPT_MAP = {k: getattr(sanscript, k) for k in dir(sanscript) if k.isupper()}
COMMON_SCHEMES = [
    "ITRANS","IAST","HK","SLP1","VELTHUIS",
    "DEVANAGARI","BENGALI","GUJARATI","ORIYA","TAMIL","TELUGU","KANNADA","MALAYALAM"
]

# Simple counters for dashboard
if "metrics" not in st.session_state:
    st.session_state.metrics = {"requests":0, "cache_hits":0, "ocr_pages":0, "last_run_time":0}

# ---------------------------
# Utility functions
# ---------------------------
def detect_script(text: str) -> str:
    counts = Counter()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPTRANGES:
            if lo <= cp <= hi:
                counts[name] += 1
    return counts.most_common(1)[0][0] if counts else "Unknown"

IAST_DIAC = re.compile(r"[āīūṛṝṅñṭḍṇśṣḥṃĀĪŪṚṜḶḸ]")
def guess_input_scheme(text: str) -> str:
    if IAST_DIAC.search(text):
        return "IAST"
    scr = detect_script(text)
    if scr == "Devanagari": return "DEVANAGARI"
    if scr == "Bengali": return "BENGALI"
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(1, len(text))
    if ascii_ratio > 0.7:
        return "ITRANS"
    return "ITRANS"

@lru_cache(maxsize=2048)
def translit_cached(key: str, text_part: str, src: str, tgt: str) -> str:
    try:
        return transliterate(text_part, getattr(sanscript, src), getattr(sanscript, tgt))
    except Exception as e:
        return f"[TRANSLIT_ERROR] {e}"

def transliterate_text(text: str, src: str, tgt: str) -> str:
    # use short hash for caching key
    key = hashlib.sha256((src + "|" + tgt + "|" + text[:3000]).encode("utf-8")).hexdigest()
    res = translit_cached(key, text, src, tgt)
    if res and res.startswith("[TRANSLIT_ERROR]") is False:
        st.session_state.metrics["cache_hits"] += 0  # placeholder to show caching used by @lru_cache
    return res

def ocr_image_bytes(img_bytes: bytes, tess_lang: str="eng") -> str:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    text = pytesseract.image_to_string(img, lang=tess_lang)
    st.session_state.metrics["ocr_pages"] += 1
    return text

def ocr_pdf_bytes(pdf_bytes: bytes, tess_lang: str="eng") -> str:
    images = convert_from_bytes(pdf_bytes)
    out = []
    for img in images:
        out.append(pytesseract.image_to_string(img, lang=tess_lang))
        st.session_state.metrics["ocr_pages"] += 1
    return "\n".join(out)

# Fidelity heuristics
def levenshtein_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()

def token_overlap_ratio(a: str, b: str) -> float:
    A, B = set(a.split()), set(b.split())
    return len(A & B) / max(1, len(A | B))

def sample_text(text: str, sample_size: int=800) -> str:
    if len(text) <= sample_size:
        return text
    start = random.randint(0, len(text)-sample_size)
    return text[start:start+sample_size]

def transliteration_fidelity(text: str, src: str, tgt: str, sample_size: int=800) -> Dict:
    sample = sample_text(text, sample_size)
    forward = transliterate_text(sample, src, tgt)
    back = transliterate_text(forward, tgt, src)
    lev = levenshtein_ratio(sample, back)
    tok = token_overlap_ratio(sample, back)
    combined = 0.6 * lev + 0.4 * tok
    # script mismatch penalty
    orig_script = detect_script(sample)
    back_script = detect_script(back)
    penalty = 0.1 if (orig_script != back_script and back_script != "Unknown") else 0.0
    combined = max(0.0, combined - penalty)
    level = ("🌟 Excellent" if combined > 0.9 else
             "👍 Good" if combined > 0.75 else
             "⚠️ Fair" if combined > 0.6 else
             "❌ Poor")
    return {"levenshtein":round(lev,3), "token_overlap":round(tok,3),
            "combined_score":round(combined,3), "level":level,
            "orig_script":orig_script, "back_script":back_script,
            "forward_sample": forward[:400], "back_sample": back[:400], "penalty":penalty}

def auto_detect_best_scheme(text: str, target: str, candidates: Optional[List[str]]=None) -> (str, Dict[str,float]):
    if candidates is None:
        candidates = ["ITRANS","IAST","HK","SLP1","VELTHUIS"]
    scores = {}
    for src in candidates:
        try:
            fid = transliteration_fidelity(text, src, target, sample_size=600)
            scores[src] = fid["combined_score"]
        except Exception:
            continue
    if not scores:
        return "ITRANS", {}
    best = max(scores, key=scores.get)
    return best, scores

# OpenAI helpers
def openai_init(key: Optional[str]=None) -> bool:
    if not OPENAI_INSTALLED:
        return False
    k = key or os.getenv("OPENAI_API_KEY")
    if not k:
        return False
    openai.api_key = k
    return True

def openai_refine(original_text: str, src: str, tgt: str, candidate: str, model: str="gpt-4o-mini") -> Optional[str]:
    if not OPENAI_INSTALLED or not getattr(openai, "api_key", None):
        return None
    system = "You are a helpful, deterministic transliteration assistant. Given source text and a candidate transliteration, correct only errors and return corrected transliteration text only."
    user = f"Source ({src}):\n{original_text}\n\nCandidate ({tgt}):\n{candidate}\n\nReturn only the corrected transliteration text."
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"system","content":system},{"role":"user","content":user}],
            temperature=0.0,
            max_tokens=1500
        )
        return resp["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

def openai_semantic_eval(original_text: str, translit_text: str, src: str, tgt: str, model: str="gpt-4o-mini") -> Optional[Dict]:
    if not OPENAI_INSTALLED or not getattr(openai, "api_key", None):
        return None
    prompt = ("Compare the source and transliteration. Return JSON: "
              "{\"score\":<0..1>, \"comment\":\"short comment\"}. Be concise.")
    user = f"Source ({src}):\n{original_text}\n\nTransliteration ({tgt}):\n{translit_text}"
    try:
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role":"system","content":prompt},{"role":"user","content":user}],
            temperature=0.0,
            max_tokens=300
        )
        txt = resp["choices"][0]["message"]["content"].strip()
        try:
            return json.loads(txt)
        except Exception:
            return {"comment": txt}
    except Exception:
        return None

# Custom dictionary
def apply_custom_dict(text: str, mapping: Dict[str,str]) -> str:
    if not mapping:
        return text
    # token-aware replacement: use word boundaries
    for k,v in mapping.items():
        pattern = r'\b' + re.escape(k) + r'\b'
        text = re.sub(pattern, v, text)
    return text

# Build zip
def build_zip(outputs: Dict[str, Dict[str,str]]) -> bytes:
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, mapping in outputs.items():
            base = os.path.splitext(fname)[0]
            for scheme, text in mapping.items():
                zf.writestr(f"{base}__{scheme}.txt", text.encode("utf-8"))
    mem.seek(0)
    return mem.read()

# Plot helper
def plot_scores(scores: Dict[str,float], title="Scheme fidelity scores"):
    names = list(scores.keys())
    vals = [scores[n] for n in names]
    fig, ax = plt.subplots()
    ax.bar(names, vals)
    ax.set_ylim(0,1)
    ax.set_ylabel("Combined fidelity score")
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    st.pyplot(fig)

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("Translit AI Studio — Streamlit-only (All features)")

# Sidebar controls
st.sidebar.header("Global Settings")
tess_lang = st.sidebar.text_input("Tesseract OCR languages (e.g., eng+hin+ben)", value="eng")
sample_size = st.sidebar.slider("Fidelity sample size (chars)", 200, 2000, 800, step=100)
enable_openai = st.sidebar.checkbox("Enable OpenAI-based refine & semantic eval (costs tokens)", value=False)
openai_key = st.sidebar.text_input("OpenAI API key (optional)", type="password")
if enable_openai and openai_key:
    ok = openai_init(openai_key)
    if not ok:
        st.sidebar.error("OpenAI init failed. Check key / install openai package.")
elif enable_openai:
    if openai_init():
        st.sidebar.success("OpenAI key found in environment.")

st.sidebar.markdown("---")
st.sidebar.subheader("Custom dictionary (one per line: from=to)")
custom_dict_text = st.sidebar.text_area("", value="Shri=श्री\nKolkata=কলकাতা", height=120)
custom_map = {}
for line in custom_dict_text.splitlines():
    if "=" in line:
        left, right = line.split("=",1)
        custom_map[left.strip()] = right.strip()

# Upload
st.header("Upload files (.txt / .pdf / images). Multi-file batch supported")
uploaded = st.file_uploader("Upload files", type=["txt","pdf","png","jpg","jpeg","tiff"], accept_multiple_files=True)

# Options
st.markdown("### Transliteration options")
targets = st.multiselect("Target schemes/scripts (choose one or more)", options=COMMON_SCHEMES, default=["DEVANAGARI","BENGALI"])
manual_src = st.selectbox("Manual input scheme (choose Auto to detect best)", ["Auto"] + COMMON_SCHEMES, index=0)
auto_best_target = st.selectbox("Auto-detect best source scheme by testing candidates for which target?", options=["(none)"]+COMMON_SCHEMES, index=0)
romanize_checkbox = st.checkbox("Also produce Romanized output (IAST) for each target", value=False)
tts_checkbox = st.checkbox("Generate TTS audio (gTTS) for selected result", value=False) if GTTS_AVAILABLE else None

run_button = st.button("Run pipeline")

# Logs area
log_placeholder = st.empty()

# Dashboard metrics
st.sidebar.subheader("Performance & Metrics")
st.sidebar.metric("Requests processed", st.session_state.metrics.get("requests",0))
st.sidebar.metric("OCR pages processed", st.session_state.metrics.get("ocr_pages",0))
st.sidebar.metric("Last run time (s)", st.session_state.metrics.get("last_run_time",0))

# Main action
if run_button and uploaded:
    start_time = time.time()
    st.session_state.metrics["requests"] += 1
    outputs_all = {}
    fidelity_all = {}
    progress = st.progress(0)
    total = len(uploaded)
    idx = 0

    for f in uploaded:
        idx += 1
        progress.progress(int((idx/total)*100))
        name = f.name
        raw = f.read()
        # read text
        if name.lower().endswith(".txt"):
            try:
                text = raw.decode("utf-8")
            except:
                text = raw.decode("latin-1", errors="ignore")
        elif name.lower().endswith(".pdf"):
            st.info(f"OCR (PDF): {name}")
            text = ocr_pdf_bytes(raw, tess_lang)
        else:
            st.info(f"OCR (Image): {name}")
            text = ocr_image_bytes(raw, tess_lang)

        if not text or not text.strip():
            st.warning(f"No text extracted for {name}. Skipping.")
            outputs_all[name] = {t:"" for t in targets}
            fidelity_all[name] = {}
            continue

        original_text = text.strip()
        # apply custom dict
        original_text = apply_custom_dict(original_text, custom_map)

        # choose source scheme
        if manual_src != "Auto":
            src_scheme = manual_src
        else:
            if auto_best_target != "(none)":
                src_scheme, cand_scores = auto_detect_best_scheme(original_text, auto_best_target)
                st.write(f"Auto-detected best source scheme for `{name}` → {src_scheme} (scores: {cand_scores})")
                if cand_scores:
                    plot_scores(cand_scores, title=f"{name}: candidate source scheme scores")
            else:
                src_scheme = guess_input_scheme(original_text)

        outputs_all[name] = {}
        fidelity_all[name] = {}

        # transliterate for each target
        for tgt in targets:
            st.write(f"Processing `{name}` → {tgt} (src={src_scheme})")
            candidate = transliterate_text(original_text, src_scheme, tgt)
            refined = candidate
            if enable_openai and OPENAI_INSTALLED and getattr(openai, "api_key", None):
                try:
                    out = openai_refine(original_text, src_scheme, tgt, candidate)
                    if out:
                        refined = out
                except Exception as e:
                    st.warning(f"OpenAI refine error for {name} {tgt}: {e}")

            outputs_all[name][tgt] = refined

            # Romanization (IAST) option
            if romanize_checkbox:
                try:
                    romanized = transliterate_text(refined, tgt, "IAST")
                except Exception:
                    romanized = ""
                outputs_all[name][f"{tgt}__IAST"] = romanized

            # fidelity
            fid = transliteration_fidelity(original_text, src_scheme, tgt, sample_size=sample_size)
            if enable_openai and OPENAI_INSTALLED and getattr(openai, "api_key", None):
                try:
                    sem = openai_semantic_eval(original_text, refined, src_scheme, tgt)
                    if sem:
                        fid["semantic_eval"] = sem
                except Exception as e:
                    st.warning(f"OpenAI semantic eval error: {e}")
            fidelity_all[name][tgt] = fid

        # show previews & download
        st.markdown(f"---\n### Results for `{name}`")
        for scheme, text_out in outputs_all[name].items():
            st.markdown(f"**{scheme}**")
            st.text_area(f"{name}_{scheme}_preview", value=text_out[:4000], height=200)
            st.download_button(f"Download {name}__{scheme}.txt", data=text_out.encode("utf-8"), file_name=f"{name}__{scheme}.txt", mime="text/plain")
            # TTS
            if tts_checkbox and GTTS_AVAILABLE:
                try:
                    tts = gTTS(text_out, lang="hi")  # heuristic: Hindi; not perfect for all target scripts
                    tmp = io.BytesIO()
                    tts.write_to_fp(tmp)
                    tmp.seek(0)
                    st.audio(tmp.read(), format="audio/mp3")
                except Exception as e:
                    st.warning(f"TTS failed: {e}")

            # fidelity summary when present
            if "__IAST" not in scheme:  # don't show fidelity for romanized extra outputs
                fid = fidelity_all[name].get(scheme, None)
                if fid:
                    st.markdown(f"Fidelity: **{fid['combined_score']}** · {fid['level']}  (lev={fid['levenshtein']}, token={fid['token_overlap']}, penalty={fid['penalty']})")
                    with st.expander("Show forward/back samples"):
                        st.write("Forward (sample):"); st.code(fid.get("forward_sample",""))
                        st.write("Back (sample):"); st.code(fid.get("back_sample",""))
                    if "semantic_eval" in fid:
                        st.write("OpenAI semantic eval:"); st.json(fid["semantic_eval"])

    # batch zip
    if outputs_all:
        zip_bytes = build_zip(outputs_all)
        st.download_button("⬇ Download All Results (ZIP)", data=zip_bytes, file_name="translit_results.zip", mime="application/zip")

    elapsed = round(time.time() - start_time, 2)
    st.session_state.metrics["last_run_time"] = elapsed
    st.success(f"Done — processed {len(uploaded)} file(s) in {elapsed}s")

    # show script coverage pie chart for first file
    first_file = next(iter(outputs_all.keys()), None)
    if first_file:
        txt = (outputs_all[first_file][list(outputs_all[first_file].keys())[0]]) if outputs_all[first_file] else ""
        if txt:
            counts = Counter()
            for ch in txt[:5000]:
                cp = ord(ch)
                for name,(lo,hi) in SCRIPTRANGES:
                    if lo<=cp<=hi:
                        counts[name] += 1
            labels = list(counts.keys())
            vals = list(counts.values())
            if vals:
                fig2, ax2 = plt.subplots()
                ax2.pie(vals, labels=labels, autopct="%1.1f%%")
                ax2.set_title(f"Script coverage (sample) — {first_file}")
                st.pyplot(fig2)

else:
    st.info("Upload files and press ▶ Run pipeline to start. Use sidebar to configure options.")

# Footer: simple usage tips
st.markdown("---")
st.markdown("**Tips:**\n- For best OCR with Indic scripts install Tesseract language packs (hin, ben, tam). Use `eng+hin+ben` etc. in Tesseract languages.\n- OpenAI features are optional and require setting `OPENAI_API_KEY` or pasting the key in sidebar.\n- Custom dictionary replacements occur before transliteration. Use word boundaries (from=to).")

