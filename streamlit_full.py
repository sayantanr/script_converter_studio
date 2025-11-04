"""
universal_translit_full.py
Full-scale Transliteration + OCR + Fidelity + OpenAI enhancement app.
Run as:
    streamlit run universal_translit_full.py      # Streamlit GUI
or:
    python universal_translit_full.py --mode fastapi --port 8000
    python universal_translit_full.py --mode flask --port 5000

System requirements: tesseract-ocr, poppler (for pdf2image)
Python dependencies: see instructions below.
"""

from __future__ import annotations
import os, io, re, zipfile, random, difflib, argparse, hashlib, json, tempfile
from typing import List, Dict, Tuple, Optional
from collections import Counter
from functools import lru_cache

# --- External libs (install these) ---
# pip install streamlit indic-transliteration pytesseract pdf2image pillow fastapi uvicorn flask openai langdetect gTTS
# system: apt-get install -y tesseract-ocr poppler-utils  (or appropriate for your OS)
try:
    import streamlit as st
except Exception:
    st = None
from PIL import Image
import pytesseract
from pdf2image import convert_from_bytes
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from langdetect import detect as lang_detect

# Optional: openai & tts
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

# Web frameworks
try:
    from fastapi import FastAPI, File, UploadFile, Form
    from fastapi.responses import StreamingResponse, PlainTextResponse, JSONResponse
    FASTAPI_AVAILABLE = True
except Exception:
    FASTAPI_AVAILABLE = False

try:
    from flask import Flask, request, send_file, jsonify
    FLASK_AVAILABLE = True
except Exception:
    FLASK_AVAILABLE = False

# ----------------------
# Utilities & constants
# ----------------------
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
    ("Cyrillic", (0x0400, 0x04FF)),
]

# accessible sanscript map (upper-case names)
SANSCRIPT_MAP = {k: getattr(sanscript, k) for k in dir(sanscript) if k.isupper()}

COMMON_SCHEMES = [
    "ITRANS","IAST","HK","SLP1","VELTHUIS",
    "DEVANAGARI","BENGALI","GUJARATI","ORIYA","TAMIL","TELUGU","KANNADA","MALAYALAM"
]

# ----------------------
# Script detection
# ----------------------
def detect_script(text: str) -> str:
    counts = Counter()
    for ch in text:
        cp = ord(ch)
        for name, (lo, hi) in SCRIPTRANGES:
            if lo <= cp <= hi:
                counts[name] += 1
    return counts.most_common(1)[0][0] if counts else "Unknown"

# ----------------------
# OCR helpers
# ----------------------
def ocr_image_bytes(img_bytes: bytes, tess_lang: str = "eng") -> str:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return pytesseract.image_to_string(img, lang=tess_lang)

def ocr_pdf_bytes(pdf_bytes: bytes, tess_lang: str = "eng") -> str:
    images = convert_from_bytes(pdf_bytes)
    pages_text = []
    for img in images:
        pages_text.append(pytesseract.image_to_string(img, lang=tess_lang))
    return "\n".join(pages_text)

# ----------------------
# Transliteration (cached)
# ----------------------
@lru_cache(maxsize=2048)
def translit_cached(text_hash: str, text: str, src: str, tgt: str) -> str:
    # text_hash is used for caching key as text may be long
    try:
        return transliterate(text, getattr(sanscript, src), getattr(sanscript, tgt))
    except Exception as e:
        return f"[TRANSLIT ERROR] {e}"

def transliterate_text(text: str, src: str, tgt: str) -> str:
    key = hashlib.sha256((src + "|" + tgt + "|" + text[:3000]).encode("utf-8")).hexdigest()
    return translit_cached(key, text, src, tgt)

# ----------------------
# Heuristics: guess input scheme
# ----------------------
IAST_DIAC = re.compile(r"[āīūṛṝṅñṭḍṇśṣḥṃĀĪŪṚṜḶḸ]")
def guess_input_scheme(text: str) -> str:
    if IAST_DIAC.search(text):
        return "IAST"
    scr = detect_script(text)
    if scr == "Devanagari": return "DEVANAGARI"
    if scr == "Bengali": return "BENGALI"
    # basic heuristic: presence of many ASCII-only words -> roman scheme
    ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(1, len(text))
    if ascii_ratio > 0.7:
        return "ITRANS"  # default fallback
    return "ITRANS"

# ----------------------
# Fidelity metrics
# ----------------------
def levenshtein_ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()

def token_overlap_ratio(a: str, b: str) -> float:
    A = set(a.split())
    B = set(b.split())
    return len(A & B) / max(1, len(A | B))

def sample_text(text: str, sample_size: int = 800) -> str:
    if len(text) <= sample_size:
        return text
    start = random.randint(0, len(text) - sample_size)
    return text[start:start + sample_size]

def transliteration_fidelity(text: str, src: str, tgt: str, sample_size: int = 800) -> Dict:
    sample = sample_text(text, sample_size)
    try:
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
        return {
            "sample_size": len(sample),
            "levenshtein": round(lev, 4),
            "token_overlap": round(tok, 4),
            "penalty": penalty,
            "combined_score": round(combined, 4),
            "level": level,
            "orig_script": orig_script,
            "back_script": back_script,
            "forward_sample": forward[:400],
            "back_sample": back[:400]
        }
    except Exception as e:
        return {"error": str(e)}

# ----------------------
# Auto-detect best input scheme (tests candidates)
# ----------------------
def auto_detect_best_scheme(text: str, target: str, candidates: Optional[List[str]] = None) -> Tuple[str, Dict[str, float]]:
    if candidates is None:
        candidates = ["ITRANS","IAST","HK","SLP1","VELTHUIS"]
    scores = {}
    for src in candidates:
        try:
            fid = transliteration_fidelity(text, src, target, sample_size=600)
            if "combined_score" in fid:
                scores[src] = fid["combined_score"]
        except Exception:
            continue
    if not scores:
        return "ITRANS", {}
    best = max(scores, key=scores.get)
    return best, scores

# ----------------------
# OpenAI helpers (optional, requires OPENAI_API_KEY in ENV)
# ----------------------
def openai_init_from_env(api_key: Optional[str] = None):
    if not OPENAI_INSTALLED:
        return False
    key = api_key or os.getenv("OPENAI_API_KEY")
    if not key:
        return False
    openai.api_key = key
    return True

def openai_refine_transliteration(original_text: str, src_scheme: str, tgt_scheme: str, translit_candidate: str,
                                  target_language_hint: str = "") -> Optional[str]:
    """
    Use OpenAI to refine candidate transliteration.
    This function sends a small prompt asking model to correct transliteration errors
    and prefer context-sensitive choices.
    """
    if not OPENAI_INSTALLED or not openai.api_key:
        return None
    # Keep prompt short and deterministic
    system = ("You are a helpful transliteration assistant. "
              "Given source text and a candidate transliteration into a target script, "
              "correct the candidate if wrong, preserving words, names, and punctuation.")
    user = (f"Source (scheme={src_scheme}):\n{original_text}\n\n"
            f"Candidate transliteration (scheme={tgt_scheme}):\n{translit_candidate}\n\n"
            f"Target language hint: {target_language_hint or 'none'}\n\n"
            "Return only the corrected transliteration text (no commentary).")
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini", # adjust if unavailable
            messages=[{"role":"system","content":system}, {"role":"user","content":user}],
            temperature=0.0,
            max_tokens=2000
        )
        out = resp["choices"][0]["message"]["content"].strip()
        return out
    except Exception:
        try:
            # fallback to legacy ChatCompletion if needed
            resp = openai.Completion.create(
                model="gpt-4o-mini",
                prompt=system + "\n\n" + user,
                max_tokens=2000,
                temperature=0.0
            )
            return resp.choices[0].text.strip()
        except Exception:
            return None

def openai_semantic_evaluate(original_text: str, translit_text: str, src_scheme: str, tgt_scheme: str) -> Optional[Dict]:
    """
    Optional semantic evaluation: ask the model whether transliteration preserves meaning.
    Returns a dict with score/comments.
    """
    if not OPENAI_INSTALLED or not openai.api_key:
        return None
    prompt = (f"Compare source text (scheme={src_scheme}) and transliteration (scheme={tgt_scheme}). "
              "If transliteration preserves the original lexical meaning and named entities, "
              "reply with JSON: {\"score\": <0..1>, \"comment\": \"...\"}. "
              "Be concise.")
    user = f"Source:\n{original_text}\n\nTransliteration:\n{translit_text}"
    try:
        resp = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":prompt}, {"role":"user","content":user}],
            temperature=0.0,
            max_tokens=300
        )
        txt = resp["choices"][0]["message"]["content"].strip()
        # attempt to parse JSON
        try:
            return json.loads(txt)
        except Exception:
            return {"comment": txt}
    except Exception:
        return None

# ----------------------
# Batch zip builder
# ----------------------
def build_zip_from_outputs(outputs: Dict[str, Dict[str, str]]) -> bytes:
    # outputs: filename -> {scheme: text}
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for fname, mapping in outputs.items():
            base = os.path.splitext(fname)[0]
            for scheme, text in mapping.items():
                zf.writestr(f"{base}__{scheme}.txt", text.encode("utf-8"))
    mem.seek(0)
    return mem.read()

# ----------------------
# Optional utilities: custom dictionary replacement
# ----------------------
def apply_custom_dictionary(text: str, custom_map: Dict[str, str]) -> str:
    # simple replace; for production use regex-based token boundaries
    for k, v in custom_map.items():
        text = text.replace(k, v)
    return text

# ----------------------
# Streamlit app
# ----------------------
def run_streamlit_app():
    if st is None:
        raise RuntimeError("Streamlit is not installed.")
    st.set_page_config(page_title="Universal Transliteration Studio", layout="wide")
    st.title("Universal Transliteration Studio — OCR + Indic Transliteration + AI Assist")

    st.sidebar.header("Settings & Tools")

    # OCR options
    tess_lang = st.sidebar.text_input("Tesseract OCR lang codes (e.g., eng+hin+ben)", value="eng")
    sample_size = st.sidebar.slider("Fidelity sample size (chars)", 200, 2000, 800, step=100)
    enable_openai = st.sidebar.checkbox("Enable OpenAI refinement & evaluation (requires OPENAI_API_KEY)", value=False)
    openai_key_input = st.sidebar.text_input("Paste OPENAI_API_KEY (optional, will be used this session)", type="password")
    if enable_openai and openai_key_input:
        ok = openai_init_from_env(openai_key_input)
        if not ok:
            st.sidebar.error("OpenAI init failed — check key or install openai package.")
    elif enable_openai:
        ok = openai_init_from_env()
        if not ok:
            st.sidebar.warning("Enable: set OPENAI_API_KEY environment variable or paste key above.")

    # Custom dictionary
    st.sidebar.subheader("Custom dictionary (one per line: from=to)")
    custom_dict_text = st.sidebar.text_area("custom dictionary", height=120, value="Shri=श्री\nKolkata=কলকাতা")
    custom_map = {}
    for line in custom_dict_text.splitlines():
        if "=" in line:
            left, right = line.split("=", 1)
            custom_map[left.strip()] = right.strip()

    # UI: upload files
    st.markdown("## Upload files (txt / pdf / images). Batch multiple files supported.")
    uploaded_files = st.file_uploader("Files", type=["txt","pdf","png","jpg","jpeg","tiff"], accept_multiple_files=True)

    # target schemes selection (allow multiple)
    st.markdown("## Transliteration options")
    default_targets = ["DEVANAGARI","BENGALI"]
    targets = st.multiselect("Target scripts / schemes", options=COMMON_SCHEMES, default=default_targets)
    manual_src = st.selectbox("Manual input scheme override (Auto tries best)", ["Auto"] + COMMON_SCHEMES, index=0)

    # OpenAI options
    openai_model = st.sidebar.text_input("OpenAI model (if enabled)", value="gpt-4o-mini")
    openai_semantic_eval = st.sidebar.checkbox("Use OpenAI semantic evaluation (may cost tokens)", value=False)

    # Action
    if uploaded_files:
        st.info(f"{len(uploaded_files)} file(s) uploaded — processing will use OCR for PDFs/images.")
        process_btn = st.button("Run Transliteration Pipeline")
        if process_btn:
            outputs: Dict[str, Dict[str, str]] = {}
            fidelity_report: Dict[str, Dict[str, Dict]] = {}
            for f in uploaded_files:
                fname = f.name
                raw = f.read()
                # extract text
                if fname.lower().endswith(".txt"):
                    try:
                        text = raw.decode("utf-8")
                    except Exception:
                        text = raw.decode("latin-1", errors="ignore")
                elif fname.lower().endswith(".pdf"):
                    st.write(f"OCR (PDF) → {fname}")
                    text = ocr_pdf_bytes(raw, tess_lang)
                else:
                    st.write(f"OCR (Image) → {fname}")
                    text = ocr_image_bytes(raw, tess_lang)
                original_text = text.strip()
                if not original_text:
                    st.warning(f"No text found for {fname}.")
                    outputs[fname] = {t: "" for t in targets}
                    fidelity_report[fname] = {}
                    continue

                # Apply custom dictionary BEFORE transliteration (optional)
                if custom_map:
                    original_text = apply_custom_dictionary(original_text, custom_map)

                # choose source scheme
                if manual_src != "Auto":
                    src_scheme = manual_src
                else:
                    # try auto best across a few schemes using first target
                    if targets:
                        src_scheme, candidate_scores = auto_detect_best_scheme(original_text, targets[0])
                        st.write(f"Auto-detected best source scheme for {fname} → {src_scheme}  (scores: {candidate_scores})")
                    else:
                        src_scheme = guess_input_scheme(original_text)

                # for each target produce transliteration, optional OpenAI refine, and fidelity report
                outputs[fname] = {}
                fidelity_report[fname] = {}
                for tgt in targets:
                    st.write(f"Transliterating {fname}: {src_scheme} → {tgt}")
                    candidate = transliterate_text(original_text, src_scheme, tgt)
                    # optional OpenAI refine
                    refined = candidate
                    if enable_openai and OPENAI_INSTALLED and openai.api_key:
                        try:
                            r = openai_refine_transliteration(original_text, src_scheme, tgt, candidate, target_language_hint=tgt)
                            if r:
                                refined = r
                        except Exception as e:
                            st.warning(f"OpenAI refine failed for {fname} {tgt}: {e}")

                    outputs[fname][tgt] = refined
                    # fidelity metrics
                    fid = transliteration_fidelity(original_text, src_scheme, tgt, sample_size=sample_size)
                    # optional OpenAI semantic evaluation
                    if enable_openai and openai_semantic_eval and OPENAI_INSTALLED and openai.api_key:
                        sem = openai_semantic_evaluate(original_text, refined, src_scheme, tgt)
                        if sem:
                            fid["semantic_eval"] = sem
                    fidelity_report[fname][tgt] = fid

                # show previews and download buttons
                st.markdown(f"### Results for `{fname}`")
                for tgt in targets:
                    txt = outputs[fname][tgt]
                    st.markdown(f"**{tgt}**")
                    st.text_area(f"{fname}_{tgt}_preview", value=txt[:4000], height=220)
                    st.download_button(f"Download {fname}__{tgt}.txt", data=txt.encode("utf-8"), file_name=f"{fname}__{tgt}.txt", mime="text/plain")
                    # fidelity summary
                    fid = fidelity_report[fname][tgt]
                    if "combined_score" in fid:
                        st.markdown(f"Fidelity: **{fid['combined_score']}** · {fid['level']}  (lev={fid['levenshtein']}, token={fid['token_overlap']}, penalty={fid['penalty']})")
                        with st.expander("Samples & Roundtrip"):
                            st.write("Forward (sample):")
                            st.code(fid.get("forward_sample",""))
                            st.write("Back (sample):")
                            st.code(fid.get("back_sample",""))
                            if "semantic_eval" in fid:
                                st.write("OpenAI semantic eval:")
                                st.json(fid["semantic_eval"])

            # batch zip download
            if outputs:
                zip_bytes = build_zip_from_outputs(outputs)
                st.download_button("⬇ Download All Outputs (ZIP)", data=zip_bytes, file_name="transliterations_batch.zip", mime="application/zip")
                st.success("Batch transliteration complete.")

    else:
        st.info("No files uploaded yet. Drag & drop files above.")

    # TTS option (extra)
    if GTTS_AVAILABLE:
        st.sidebar.markdown("---")
        st.sidebar.header("Audio (gTTS)")
        tts_enable = st.sidebar.checkbox("Enable TTS for last transliteration", value=False)
        if tts_enable:
            st.info("TTS will generate audio for the last transliterated text preview when available.")

# ----------------------
# FastAPI endpoint (optional)
# ----------------------
fastapi_app = None
if FASTAPI_AVAILABLE:
    fastapi_app = FastAPI(title="Transliteration API (universal)")

    @fastapi_app.post("/transliterate")
    async def api_transliterate(
        file: UploadFile = File(...),
        tgt: List[str] = Form(...),
        src: str = Form("Auto"),
        tess_lang: str = Form("eng"),
        enable_openai: bool = Form(False),
        sample_size: int = Form(800)
    ):
        data = await file.read()
        fname = file.filename
        if fname.lower().endswith(".txt"):
            try:
                text = data.decode("utf-8")
            except:
                text = data.decode("latin-1", errors="ignore")
        elif fname.lower().endswith(".pdf"):
            text = ocr_pdf_bytes(data, tess_lang)
        else:
            text = ocr_image_bytes(data, tess_lang)
        if not text.strip():
            return JSONResponse({"error":"no text extracted"}, status_code=400)

        if src != "Auto":
            src_scheme = src
        else:
            src_scheme = guess_input_scheme(text)

        results = {}
        fidelity = {}
        for t in tgt:
            candidate = transliterate_text(text, src_scheme, t)
            if enable_openai and OPENAI_INSTALLED and openai.api_key:
                ref = openai_refine_transliteration(text, src_scheme, t, candidate, target_language_hint=t)
                if ref:
                    candidate = ref
            results[t] = candidate
            fidelity[t] = transliteration_fidelity(text, src_scheme, t, sample_size=sample_size)

        if len(tgt) == 1:
            return PlainTextResponse(results[tgt[0]])
        # else zip
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
            for scheme, content in results.items():
                zf.writestr(f"{fname}__{scheme}.txt", content.encode("utf-8"))
        mem.seek(0)
        return StreamingResponse(mem, media_type="application/zip")

# ----------------------
# Flask endpoint (optional)
# ----------------------
flask_app = None
if FLASK_AVAILABLE:
    flask_app = Flask(__name__)

    @flask_app.route("/transliterate", methods=["POST"])
    def flask_transliterate():
        if "file" not in request.files:
            return jsonify({"error":"no file"}), 400
        f = request.files["file"]
        tgt = request.form.getlist("tgt")
        src = request.form.get("src","Auto")
        tess_lang = request.form.get("tess_lang","eng")
        enable_openai = request.form.get("enable_openai","false").lower() == "true"
        data = f.read()
        fname = f.filename
        if fname.lower().endswith(".txt"):
            try: text = data.decode("utf-8")
            except: text = data.decode("latin-1", errors="ignore")
        elif fname.lower().endswith(".pdf"):
            text = ocr_pdf_bytes(data, tess_lang)
        else:
            text = ocr_image_bytes(data, tess_lang)
        if not text.strip():
            return jsonify({"error":"no text extracted"}), 400
        src_scheme = src if src != "Auto" else guess_input_scheme(text)
        results = {}
        for t in tgt:
            candidate = transliterate_text(text, src_scheme, t)
            if enable_openai and OPENAI_INSTALLED and openai.api_key:
                ref = openai_refine_transliteration(text, src_scheme, t, candidate, target_language_hint=t)
                if ref:
                    candidate = ref
            results[t] = candidate
        if len(tgt) == 1:
            return results[tgt[0]]
        mem = io.BytesIO()
        with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
            for k, v in results.items():
                zf.writestr(f"{fname}__{k}.txt", v.encode("utf-8"))
        mem.seek(0)
        return send_file(mem, mimetype="application/zip", as_attachment=True, download_name="transliterations.zip")

# ----------------------
# CLI entrypoint
# ----------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["streamlit","fastapi","flask"], default="streamlit")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    if args.mode == "streamlit":
        # Launch streamlit programmatically by shelling out (cleanest)
        os.system(f"streamlit run {__file__}")
    elif args.mode == "fastapi":
        if not FASTAPI_AVAILABLE:
            print("FastAPI not installed. Install fastapi and uvicorn.")
            return
        import uvicorn
        uvicorn.run("universal_translit_full:fastapi_app", host="0.0.0.0", port=args.port, reload=True)
    elif args.mode == "flask":
        if not FLASK_AVAILABLE:
            print("Flask not installed.")
            return
        flask_app.run(host="0.0.0.0", port=args.port)

if __name__ == "__main__":
    main()
