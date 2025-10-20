# app.py
import os, io, json, re, base64
from typing import List, Dict, Any, Tuple, Set, Optional
from dataclasses import dataclass

import streamlit as st
from PIL import Image
import pandas as pd
from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
# Streamlit App Page Title
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Rule-Based Caption Generator", layout="wide")

# ─────────────────────────────────────────────────────────────────────────────
# OpenAI Key
# ─────────────────────────────────────────────────────────────────────────────
try:
    import streamlit as st
    if "OPENAI_API_KEY" in st.secrets:
        os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except ImportError:
    pass  # Not in Streamlit

# ─────────────────────────────────────────────────────────────────────────────
# Style Block For The Captions (Otherwise they sound chatgpty)
# ─────────────────────────────────────────────────────────────────────────────
STYLE_BLOCK = """
STYLE GUIDE:
- Tone: Warm, inviting, confident; guest-centric.
- Voice: Concrete and specific; present tense; show benefits over features.
- Diction: Everyday words; natural rhythm; avoid filler.
- Sentence shape: short-to-medium; active voice.
- Avoid: cozy, stunning, amazing, perfect for, must-see, ultimate, beautiful, very, really, super, incredible, delightful
- Apply style only to wording; do not change facts or add information.
""".strip()

# Slightly creative on first pass, steadier on revision
GENERATE_TEMP = 0.35
REVISE_TEMP   = 0.20

# How many top-priority amenities to emphasize in the caption (if visible & allowed)
MAX_AMENITIES_TO_MENTION = 2

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def to_data_url(image_bytes: bytes, mime: str = "image/jpeg") -> str:
    if not (mime and mime.startswith("image/")):
        mime = "image/jpeg"
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"

def parse_json_strict(text: str) -> Dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?|```$", "", str(text).strip(), flags=re.MULTILINE)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise

def normalize_priority(p: str) -> str:
    p = (p or "").strip().lower()
    if p in {"foundational","foundation"}: return "foundational"
    if p == "critical": return "critical"
    if p in {"recommended","recommendation"}: return "recommended"
    if p == "optional": return "optional"
    return "optional"

PRIORITY_ORDER = ["foundational", "critical", "recommended", "optional"]

# Text normalization + fuzzy helpers for amenity matching
def _normalize_amenity(s: str) -> str:

    s = (s or "").strip().lower()
    s = s.replace("–", "-").replace("—", "-").replace("’", "'")
    s = re.sub(r"[^a-z0-9\s\-\']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _token_set(s: str) -> Set[str]:
    stop = {"the","a","an","on","in","at","with","and","or","of","to"}
    return {t for t in _normalize_amenity(s).split() if t and t not in stop}

def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b: return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0

# ─────────────────────────────────────────────────────────────────────────────
# Load rules from 
# ─────────────────────────────────────────────────────────────────────────────
def load_rules_from_text(txt: str) -> List[Dict[str, Any]]:
    txt = (txt or "").strip()
    if not txt:
        return []
    # Try JSON first (including [[...]] shape)
    try:
        data = json.loads(txt)
        while isinstance(data, list) and len(data) == 1 and isinstance(data[0], list):
            data = data[0]
        if isinstance(data, list):
            return [d for d in data if isinstance(d, dict)]
        if isinstance(data, dict):
            return [data]
    except Exception:
        pass
    # NDJSON lines
    rules_nd = []
    ndjson_ok = True
    for line in txt.splitlines():
        s = line.strip()
        if not s: continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                rules_nd.append(obj)
            else:
                ndjson_ok = False; break
        except Exception:
            ndjson_ok = False; break
    if ndjson_ok and rules_nd:
        return rules_nd
    # Salvage { ... } objects from messy arrays
    obj_candidates = re.findall(r"\{[^{}]*\}", txt, flags=re.DOTALL)
    salvaged = []
    for chunk in obj_candidates:
        try:
            d = json.loads(chunk)
            if isinstance(d, dict):
                salvaged.append(d)
        except Exception:
            cleaned = re.sub(r",\s*([}\]])", r"\1", chunk)
            try:
                d = json.loads(cleaned)
                if isinstance(d, dict):
                    salvaged.append(d)
            except Exception:
                pass
    if salvaged:
        return salvaged
    # key:value blocks
    blocks = re.split(r"(?:^\s*-{3,}\s*$)|(?:\n\s*\n)", txt, flags=re.MULTILINE)
    rules_kv: List[Dict[str, Any]] = []
    for raw in blocks:
        block = (raw or "").strip()
        if not block: continue
        cur: Dict[str, Any] = {}
        for line in block.splitlines():
            m = re.match(r"^\s*([A-Za-z_]+)\s*:\s*(.*)$", line)
            if m:
                key = m.group(1).strip().lower()
                val = m.group(2).strip().strip('"').strip("'")
                cur[key] = val
        if cur.get("priority") and cur.get("rule"):
            cur.setdefault("type", "positive")
            cur.setdefault("reason", "")
            rules_kv.append(cur)
    return rules_kv

def summarize_rules_for_prompt(rules: List[Dict[str, Any]]) -> str:
    buckets = {k: [] for k in PRIORITY_ORDER}
    for r in rules:
        pr = normalize_priority(r.get("priority"))
        t = (r.get("type") or "positive").strip().lower()
        buckets[pr].append({"rule": str(r.get("rule","")).strip(), "type": t})
    lines = ["Follow ONLY these rules, ordered by importance (higher must be satisfied first):"]
    for pr in PRIORITY_ORDER:
        if not buckets[pr]: continue
        lines.append(f"{pr.UPPER() if hasattr(pr,'UPPER') else pr.upper()}:")
        for item in buckets[pr]:
            t = "positive" if item["type"] not in {"negative","avoid"} else "negative"
            lines.append(f"- ({t}) {item['rule']}")
    return "\n".join(lines) if len(lines) > 1 else "(no rules provided)"

def compact_rules_json(rules: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    return [{
        "priority": normalize_priority(r.get("priority")),
        "type": (r.get("type") or "positive").strip().lower(),
        "rule": str(r.get("rule","")).strip()
    } for r in rules]

# ─────────────────────────────────────────────────────────────────────────────
# Load amenities (allowlist)
# ─────────────────────────────────────────────────────────────────────────────
def load_amenities_from_text(txt: str) -> Set[str]:
    """
    Accepts:
      1) JSON object of categories -> list of amenities
      2) JSON array of amenities
      3) NDJSON (one amenity per line)
      4) Plain text, one per line
    Returns lowercased tokens.
    """
    txt = (txt or "").strip()
    if not txt:
        return set()
    # JSON
    try:
        data = json.loads(txt)
        if isinstance(data, dict):
            items = []
            for _, v in data.items():
                if isinstance(v, list):
                    items.extend(v)
            return {str(x).strip().lower() for x in items if str(x).strip()}
        if isinstance(data, list):
            return {str(x).strip().lower() for x in data if str(x).strip()}
    except Exception:
        pass
    # NDJSON or per-line
    result: Set[str] = set()
    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                val = obj.get("amenity") or obj.get("name")
                if val:
                    result.add(str(val).strip().lower())
            elif isinstance(obj, str):
                result.add(obj.strip().lower())
        except Exception:
            result.add(s.lower())
    return {x for x in result if x}

# ─────────────────────────────────────────────────────────────────────────────
# Load amenities priority hierarchy with fuzzy index
# ─────────────────────────────────────────────────────────────────────────────
def load_amenities_priority_from_text(txt: str) -> Dict[str, Dict[str, Any]]:
    """
    Parses amenities_ordered.txt (nested categories). Returns a map:
      amenity_lower -> {rank, category, subcat, label, norm, tokens}
    """
    txt = (txt or "").strip()
    if not txt:
        return {}
    # parse tolerant JSON (remove trailing commas)
    try:
        data = json.loads(re.sub(r",\s*([\]}])", r"\1", txt))
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
        if not m: return {}
        try:
            data = json.loads(re.sub(r",\s*([\]}])", r"\1", m.group(0)))
        except Exception:
            return {}

    if not isinstance(data, dict):
        return {}

    amenity_map: Dict[str, Dict[str, Any]] = {}
    cat_num_re = re.compile(r"category\s*(\d+)", re.IGNORECASE)

    def add_items(items, rank: int, cat_name: str, subcat: Optional[str]):
        for it in items:
            label = str(it).strip()
            if not label:
                continue
            key_lower = label.lower()
            norm = _normalize_amenity(label)
            tokens = _token_set(label)
            amenity_map[key_lower] = {
                "rank": rank,
                "category": cat_name,
                "subcat": subcat,
                "label": label,
                "norm": norm,
                "tokens": tokens,
            }

    for cat_key, cat_val in data.items():
        mnum = cat_num_re.search(str(cat_key))
        rank = int(mnum.group(1)) if mnum else 999
        if isinstance(cat_val, list):
            add_items(cat_val, rank, str(cat_key), None)
        elif isinstance(cat_val, dict):
            for sub_key, sub_val in cat_val.items():
                if isinstance(sub_val, list):
                    add_items(sub_val, rank, str(cat_key), str(sub_key))
                elif isinstance(sub_val, dict):
                    for sub2_key, sub2_val in sub_val.items():
                        if isinstance(sub2_val, list):
                            add_items(sub2_val, rank, str(cat_key), f"{sub_key} / {sub2_key}")
    return amenity_map

# Amenity policy text for caption prompts
def build_amenity_policy(allowed_amenities: Set[str], detected: List[str],
                         ordered_pick: List[str] = None,
                         ordered_map: Dict[str, Dict[str, Any]] = None) -> str:
    if not allowed_amenities:
        return ""
    if not detected:
        return (
            "Amenity policy:\n"
            "- Only mention amenities if they are clearly visible AND present in the allowlist I provided.\n"
            "- If none are visible from the allowlist, do not mention any amenities."
        )
    if ordered_pick:
        pretty = ", ".join(ordered_pick)
        return (
            "Amenity policy:\n"
            "- Mention amenities ONLY if clearly visible AND present in the allowlist.\n"
            f"- Prefer higher-priority amenities when multiple are visible. Emphasize: {pretty}.\n"
            "- Do not mention amenities outside the allowlist."
        )
    return (
        "Amenity policy:\n"
        "- Mention amenities ONLY if clearly visible AND present in the allowlist.\n"
        f"- Visible allowed amenities in this photo: {', '.join(sorted(detected))}.\n"
        "- Do not mention amenities outside the allowlist."
    )

# ─────────────────────────────────────────────────────────────────────────────
# Detect which amenities are visible in the photo 
# ─────────────────────────────────────────────────────────────────────────────
def detect_allowed_amenities_in_image(image_bytes: bytes, mime: str, allowed: Set[str], model: str) -> List[str]:
    if not allowed:
        return []
    data_url = to_data_url(image_bytes, mime)
    allowlist_txt = ", ".join(sorted(allowed))[:8000]
    user_text = f"""
From the following allowlist of amenities, select ONLY those that are clearly VISIBLE in the photo.
Return strict JSON: {{"visible_allowed_amenities": ["<token1>","<token2>", ...]}}

Allowlist (tokens, case-insensitive):
{allowlist_txt}
""".strip()
    resp = openai.chat.completions.create(
        model=model, temperature=0,
        messages=[
            {"role":"system","content":"You identify visible amenities strictly from a given allowlist. Return JSON only."},
            {"role":"user","content":[
                {"type":"text","text": user_text},
                {"type":"image_url","image_url":{"url": data_url}}
            ]}
        ]
    )
    data = parse_json_strict(resp.choices[0].message.content)
    raw = data.get("visible_allowed_amenities", []) or []
    out = []
    for x in raw:
        t = str(x).strip().lower()
        if t in allowed and t not in out:
            out.append(t)
    return out

# ─────────────────────────────────────────────────────────────────────────────
# Rank detected amenities using amenities_ordered + fuzzy matching
# ─────────────────────────────────────────────────────────────────────────────
def rank_detected_amenities(
    detected: List[str],
    ordered_map: Dict[str, Dict[str, Any]],
    jaccard_threshold: float = 0.8
) -> List[Dict[str, Any]]:
    """
    Map detected tokens to ordered_map entries:
      - exact lowercase match
      - normalized match
      - fuzzy: token-set Jaccard ≥ threshold
    Returns sorted list by (rank asc, label).
    """
    if not detected:
        return []

    # Build auxiliary indices for normalized and tokens
    norm_index: Dict[str, str] = {}      
    token_index: Dict[str, Set[str]] = {} 
    for k, meta in ordered_map.items():
        norm_index[meta.get("norm","")] = k
        token_index[k] = meta.get("tokens", set())

    out: List[Dict[str, Any]] = []
    for raw in detected:
        det_label = str(raw).strip()
        det_lower = det_label.lower()
        det_norm  = _normalize_amenity(det_label)
        det_tokens = _token_set(det_label)

        chosen_key = None
        match_kind = "exact"

        # 1) exact lowercase
        if det_lower in ordered_map:
            chosen_key = det_lower
            match_kind = "exact"
        # 2) normalized
        elif det_norm in norm_index:
            chosen_key = norm_index[det_norm]
            match_kind = "normalized"
        else:
            # 3) fuzzy token-set Jaccard
            best_k, best_score = None, 0.0
            for k, toks in token_index.items():
                score = _jaccard(det_tokens, toks)
                if score > best_score:
                    best_k, best_score = k, score
            if best_k and best_score >= jaccard_threshold:
                chosen_key = best_k
                match_kind = f"fuzzy:{best_score:.2f}"

        if chosen_key:
            meta = ordered_map[chosen_key]
            out.append({
                "token": det_lower,
                "label": meta.get("label") or det_label,
                "rank": meta.get("rank", 999),
                "category": meta.get("category"),
                "subcat": meta.get("subcat"),
                "match": match_kind,
            })
        else:
            # fall back (still include, but low priority)
            out.append({
                "token": det_lower,
                "label": det_label,
                "rank": 999,
                "category": "Uncategorized",
                "subcat": None,
                "match": "unmatched",
            })

    out.sort(key=lambda x: (x["rank"], x["label"]))
    return out

def choose_top_amenities_for_caption(detected_ranked: List[Dict[str, Any]],
                                     max_n: int = MAX_AMENITIES_TO_MENTION) -> List[Dict[str, Any]]:
    return detected_ranked[:max_n] if detected_ranked else []

# ─────────────────────────────────────────────────────────────────────────────
# Caption pipeline (rules, amenities, style)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class EvalResult:
    caption: str
    per_rule: List[Dict[str, Any]]
    violations_summary: str

def _ask_for_caption(image_b64_url: str, rules_block: str, model: str, amenity_policy: str = "") -> str:
    """Generate exactly one caption guided only by rules (+ amenity policy + fixed style)."""
    sections = [
        "Create exactly ONE caption for the photo.",
        rules_block
    ]
    if amenity_policy:
        sections.append(amenity_policy)
    sections.append(STYLE_BLOCK)
    sections.append('Return strict JSON only:\n{"caption":"<text>"}')
    user_text = "\n\n".join(sections)

    resp = openai.chat.completions.create(
        model=model, temperature=GENERATE_TEMP,
        messages=[
            {"role":"system",
             "content":"You write listing photo captions that strictly follow user-provided rules (and amenity policy when present). Style guidance affects ONLY wording; never change facts."},
            {"role":"user","content":[
                {"type":"text","text": user_text},
                {"type":"image_url","image_url":{"url": image_b64_url}}
            ]}
        ],
    )
    data = parse_json_strict(resp.choices[0].message.content)
    return str(data.get("caption","")).strip()

def _evaluate_caption(image_b64_url: str, caption: str, rules_json: List[Dict[str,str]], model: str) -> EvalResult:
    payload = {"caption": caption, "rules": rules_json}
    user_text = """
Evaluate the caption STRICTLY against the provided rules ONLY.
Return strict JSON:
{
  "per_rule": [
    {"priority":"...","rule":"...","result":"pass|fail","reason":"<=12 words"}
  ],
  "violations_summary": "<<=20 words; mention highest priority misses first>"
}
""".strip()
    resp = openai.chat.completions.create(
        model=model, temperature=0,
        messages=[
            {"role":"system","content":"You are a strict rule compliance evaluator. Return JSON only."},
            {"role":"user","content":[
                {"type":"text","text": json.dumps(payload, ensure_ascii=False)},
                {"type":"text","text": user_text},
                {"type":"image_url","image_url":{"url": image_b64_url}}
            ]}
        ],
    )
    data = parse_json_strict(resp.choices[0].message.content)
    return EvalResult(
        caption=caption,
        per_rule=data.get("per_rule", []),
        violations_summary=str(data.get("violations_summary",""))
    )

def _needs_revision(per_rule: List[Dict[str,Any]]) -> Tuple[bool, List[str]]:
    failing_high = []
    for pr in per_rule:
        if str(pr.get("result","")).lower() == "fail":
            p = normalize_priority(pr.get("priority"))
            if p in {"foundational","critical"}:
                failing_high.append(pr.get("rule",""))
    return (len(failing_high) > 0), failing_high

def _revise_caption(image_b64_url: str, caption: str, rules_block: str,
                    failing_rules: List[str], model: str, amenity_policy: str = "") -> str:
    list_txt = "\n".join(f"- {r}" for r in failing_rules[:12])
    parts = [
        "Revise this caption so it satisfies ALL of the following higher-priority rules:",
        list_txt,
        "Keep the caption consistent with the full rules block" + (" and amenity policy" if amenity_policy else "") + ":",
        rules_block
    ]
    if amenity_policy:
        parts.append(amenity_policy)
    parts.append(STYLE_BLOCK)
    parts.append('Return strict JSON only:\n{"caption":"<revised>"}')
    user_text = "\n\n".join(parts)

    resp = openai.chat.completions.create(
        model=model, temperature=REVISE_TEMP,
        messages=[
            {"role":"system",
             "content":"You revise captions to meet specified rules only. Style guidance affects ONLY wording; never change facts."},
            {"role":"user","content":[
                {"type":"text","text": f"Original: {caption}"},
                {"type":"text","text": user_text},
                {"type":"image_url","image_url":{"url": image_b64_url}}
            ]}
        ],
    )
    data = parse_json_strict(resp.choices[0].message.content)
    return str(data.get("caption","")).strip()

def generate_rules_only_caption(image_bytes: bytes,
                                mime: str,
                                rules: List[Dict[str, Any]],
                                model: str,
                                max_revisions: int = 3,
                                allowed_amenities: Set[str] = None,
                                ordered_map: Dict[str, Dict[str, Any]] = None
                                ) -> Tuple[EvalResult, List[str], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Generate one caption guided only by rules.
    Amenities logic:
      - detect visible amenities from allowlist
      - rank them by amenities_ordered.txt (if provided) with normalization + fuzzy matching
      - prefer top-N for mention in the caption
    Returns (EvalResult, detected_tokens, detected_ranked, chosen_for_caption)
    """
    allowed_amenities = allowed_amenities or set()
    rules_block = summarize_rules_for_prompt(rules)
    rules_json = compact_rules_json(rules)

    # Detect visible allowed amenities
    detected = detect_allowed_amenities_in_image(image_bytes, mime, allowed_amenities, model) if allowed_amenities else []

    # Rank by priority if ordered_map provided (with fuzzy alignment)
    detected_ranked: List[Dict[str, Any]] = rank_detected_amenities(detected, ordered_map or {}) if detected else []
    chosen = choose_top_amenities_for_caption(detected_ranked, MAX_AMENITIES_TO_MENTION)

    # Amenity policy (prefer chosen)
    chosen_labels = [c["label"] for c in chosen]
    amenity_policy = build_amenity_policy(allowed_amenities, detected, ordered_pick=chosen_labels, ordered_map=ordered_map)

    # Generate + possibly revise
    image_url = to_data_url(image_bytes, mime)
    caption = _ask_for_caption(image_url, rules_block, model, amenity_policy=amenity_policy)
    eval_res = _evaluate_caption(image_url, caption, rules_json, model)
    needs_rev, failing_rules = _needs_revision(eval_res.per_rule)

    rev = 0
    while needs_rev and rev < max_revisions:
        caption = _revise_caption(image_url, caption, rules_block, failing_rules, model, amenity_policy=amenity_policy)
        eval_res = _evaluate_caption(image_url, caption, rules_json, model)
        needs_rev, failing_rules = _needs_revision(eval_res.per_rule)
        rev += 1

    return eval_res, detected, detected_ranked, chosen

# ─────────────────────────────────────────────────────────────────────────────
# The Streamlit App Code Starts Here
# ─────────────────────────────────────────────────────────────────────────────
st.title("Rule Based Caption Generator")

st.sidebar.header("Settings")
model_choice = st.sidebar.selectbox(
    "Model",
    options=["gpt-4o-mini", "gpt-4o"],
    index=0,
    help="Use gpt-4o-mini for speed/cost; gpt-4o for maximum fidelity."
)
max_revs = st.sidebar.slider("Max auto-revisions (if foundational/critical fail)", 0, 5, 3, 1)

st.markdown("Upload rules file.")
rules_file = st.file_uploader("Rules (.txt)", type=["txt"])

st.markdown("Upload Airbnb amenities allowlist")
amenities_file = st.file_uploader("amenities_categories.txt", type=["txt"])

# NEW: Upload amenities priority hierarchy (Category 1..4)
st.markdown("Upload Airbnb amenities priority hierarchy")
amenities_ordered_file = st.file_uploader("amenities_ordered.txt", type=["txt"])

rules: List[Dict[str,Any]] = []
allowed_amenities: Set[str] = set()
ordered_map: Dict[str, Dict[str, Any]] = {}

# Parse rules
if rules_file:
    try:
        txt = rules_file.read().decode("utf-8", errors="replace")
        rules = load_rules_from_text(txt)
        if not rules:
            st.error("Could not parse any rules. Use JSON/NDJSON inside .txt, or key:value blocks separated by blank lines or '---'.")
    except Exception as e:
        st.error(f"Error reading rules: {e}")

# Parse amenities list
if amenities_file:
    try:
        txt = amenities_file.read().decode("utf-8", errors="replace")
        allowed_amenities = load_amenities_from_text(txt)
        if not allowed_amenities:
            st.warning("Parsed the amenities file but found no amenities. Check the format.")
    except Exception as e:
        st.error(f"Error reading amenities file: {e}")

# Parse amenities ordered hierarchy
if amenities_ordered_file:
    try:
        txt = amenities_ordered_file.read().decode("utf-8", errors="replace")
        ordered_map = load_amenities_priority_from_text(txt)
        if not ordered_map:
            st.warning("Parsed amenities_ordered.txt but couldn't extract priorities. Check the structure.")
    except Exception as e:
        st.error(f"Error reading amenities_ordered.txt: {e}")

# Preview sections
if rules:
    with st.expander("View parsed rules"):
        df = pd.DataFrame([{
            "priority": normalize_priority(r.get("priority")),
            "type": (r.get("type") or "positive").lower(),
            "rule": r.get("rule",""),
            "reason": r.get("reason","")
        } for r in rules])
        st.dataframe(df)

if allowed_amenities:
    with st.expander(f"View parsed amenities allowlist ({len(allowed_amenities)})"):
        sample = sorted(list(allowed_amenities))[:2000]
        st.write(", ".join(sample) if sample else "—")

if ordered_map:
    with st.expander("View parsed amenities priority (sample)"):
        rows = [{"amenity": v["label"], "rank": v["rank"], "category": v["category"], "subcategory": v.get("subcat") or ""} 
                for k, v in list(ordered_map.items())[:50]]
        st.dataframe(pd.DataFrame(rows))

st.markdown("Upload images")
uploads = st.file_uploader("Images", type=["jpg","jpeg","png","webp"], accept_multiple_files=True)

if not openai.api_key:
    st.warning("Set OPENAI_API_KEY in .env or Streamlit Secrets and restart.")

if uploads and rules:
    out_rows = []
    for f in uploads:
        img_bytes = f.read()
        # Preview
        try:
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        except Exception:
            img = None

        st.markdown("---")
        cols = st.columns([1,2])
        with cols[0]:
            if img is not None:
                st.image(img, caption=f.name)
            else:
                st.write(f.name)

        with cols[1]:
            with st.spinner(f"Generating caption for {f.name}..."):
                try:
                    result, detected, detected_ranked, chosen = generate_rules_only_caption(
                        img_bytes, f.type, rules, model_choice, max_revisions=max_revs,
                        allowed_amenities=allowed_amenities,
                        ordered_map=ordered_map
                    )
                except Exception as e:
                    st.error(f"Caption error: {e}")
                    continue

            st.subheader("Final caption")
            st.markdown(f"**{result.caption}**")

            # Detected amenities (allowed)
            if allowed_amenities:
                st.markdown("**Detected allowed amenities in this photo:** " + (", ".join(sorted(detected)) if detected else "—"))

            # Priority decision (now includes match rationale)
            if detected_ranked:
                if chosen:
                    chosen_str = ", ".join(f"{c['label']} (priority {c['rank']}; {c['match']})" for c in chosen)
                    st.markdown(f"**Priority decision:** emphasizing {chosen_str} based on amenities_ordered.txt.")
                else:
                    st.markdown("**Priority decision:** no high-priority amenity detected; none emphasized.")

            # Unmet rules (by priority)
            fails = [pr for pr in result.per_rule if str(pr.get("result","")).lower() == "fail"]
            if fails:
                st.markdown("**Unmet rules (by priority)**")
                for pr in PRIORITY_ORDER:
                    grp = [x for x in fails if normalize_priority(x.get("priority")) == pr]
                    if grp:
                        with st.expander(f"{pr.capitalize()} ({len(grp)} failed)"):
                            for x in grp:
                                st.markdown(f"- {x.get('rule','')} _(reason: {x.get('reason','')})_")
            else:
                st.markdown("_All checked rules satisfied._")

            out_rows.append({
                "file": f.name,
                "caption": result.caption,
                "amenities_detected": ", ".join(sorted(detected)) if detected else "",
                "amenities_emphasized": ", ".join([c["label"] for c in chosen]) if chosen else ""
            })

    if out_rows:
        st.markdown("---")
        st.subheader("Export")
        df_out = pd.DataFrame(out_rows)
        st.dataframe(df_out)
        st.download_button(
            "Download captions CSV",
            data=df_out.to_csv(index=False).encode("utf-8"),
            file_name="captions_rules_only_with_amenities_prioritized.csv",
            mime="text/csv",
        )
elif uploads and not rules:
    st.info("Please upload a .txt rules file first.")
elif rules and not uploads:
    st.info("Upload images to generate captions.")
else:
    st.info("Upload your rules, (optional) amenities files, and images to begin.")
