"""Class naming: resolve requested classes to source vocabularies and build per-source queries.

Registries (Hugging Face, Kaggle) are English and match dataset names, so they get the canonical
English name, a few synonyms and broader context words. Image search engines (Openverse,
Wikimedia) also get local-language names. Ambiguous words never become synonyms.
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

from src.models.requirements import ClassTerms

# Built-in names for frequent classes, used when a saved requirement has no class_terms.
# Each entry: canonical English, English synonyms, Vietnamese names, context words, senses to avoid.
LEXICON: tuple[tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...] = (
    ("motorcycle", ("motorbike", "motor bike", "motor"), ("xe máy", "xe mô tô"), ("vehicle", "traffic"),
     ("kick scooter", "e-scooter", "electric scooter", "motorcycle helmet")),
    ("car", ("automobile",), ("ô tô", "xe hơi"), ("vehicle", "traffic"), ("car interior",)),
    ("bicycle", (), ("xe đạp",), ("vehicle", "traffic"), ("motorcycle",)),
    ("bus", (), ("xe buýt",), ("vehicle", "traffic"), ()),
    ("truck", ("lorry",), ("xe tải",), ("vehicle", "traffic"), ()),
    ("person", ("pedestrian", "people"), ("người",), ("street",), ()),
    ("dog", (), ("chó",), ("pet", "animal"), ("hot dog",)),
    ("cat", (), ("mèo",), ("pet", "animal"), ()),
    ("helmet", ("safety helmet",), ("mũ bảo hiểm", "nón bảo hiểm"), ("rider", "construction"), ()),
    ("license plate", ("number plate", "licence plate"), ("biển số xe", "biển số"), ("vehicle", "car"), ()),
    ("traffic light", ("traffic signal",), ("đèn giao thông",), ("traffic", "road"), ()),
    ("motor scooter", (), ("xe tay ga", "xe ga"), ("vehicle", "traffic"), ("kick scooter",)),
    ("pothole", (), ("ổ gà",), ("road damage", "road"), ()),
    ("fire", ("flame",), ("lửa", "đám cháy"), ("wildfire",), ("fire truck", "fire hydrant")),
    ("smoke", (), ("khói",), ("wildfire",), ()),
)

# Words that name several different objects; they are kept out of synonyms.
AMBIGUOUS = {"scooter", "bike", "vehicle", "vehicles", "object", "objects", "thing", "photo", "image"}

TASK_WORDS = {
    "object_detection": ("detection", "yolo"),
    "classification": ("classification",),
    "segmentation": ("segmentation",),
    "keypoint": ("keypoint", "pose"),
}


def normalize(text: str) -> str:
    """Casefold, strip Vietnamese diacritics and punctuation: 'Xe_máy!' -> 'xe may'."""
    plain = unicodedata.normalize("NFKD", str(text).casefold().replace("đ", "d"))
    plain = "".join(char for char in plain if not unicodedata.combining(char))
    return re.sub(r"[\W_]+", " ", plain).strip()


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def variants(text: str) -> set[str]:
    """Normalized forms of a label, including the singular of its last word."""
    base = normalize(text)
    if not base:
        return set()
    words = base.split()
    forms = {base, " ".join(words[:-1] + [_singular(words[-1])])}
    forms.add(base.replace(" ", ""))
    return {form for form in forms if form}


def _lexicon_entry(name: str):
    wanted = variants(name)
    for entry in LEXICON:
        en, synonyms, local, _, _ = entry
        if wanted & set().union(*(variants(term) for term in (en, *synonyms, *local))):
            return entry
    return None


def _clean(terms: Iterable[str], banned: set[str]) -> list[str]:
    seen, result = set(), []
    for term in terms:
        key = normalize(term)
        if key and key not in seen and key not in banned and key not in AMBIGUOUS:
            seen.add(key)
            result.append(term.strip())
    return result


def resolve_terms(requirement) -> list[ClassTerms]:
    """Return one ClassTerms per requested class, from the requirement or the built-in lexicon."""
    data = requirement if isinstance(requirement, dict) else requirement.model_dump(mode="json")
    provided = {normalize(item["name"]): item for item in data.get("class_terms") or []}
    keyword_groups = data.get("search_keywords_by_language") or {}
    classes = data.get("classes") or []
    resolved = []
    for name in classes:
        item = provided.get(normalize(name))
        if item:
            terms = ClassTerms.model_validate({**item, "name": name})
        else:
            entry = _lexicon_entry(name)
            if entry:
                en, synonyms, vi, context, avoid = entry
                terms = ClassTerms(name=name, en=en, synonyms=list(synonyms), local={"vi": list(vi)},
                                   context=list(context), avoid=list(avoid))
            else:
                terms = ClassTerms(name=name, en=name.replace("_", " ").strip())
            # A single-class request can safely borrow its non-English keywords as local names.
            if len(classes) == 1:
                for language, words in keyword_groups.items():
                    if language not in ("en", "und"):
                        terms.local.setdefault(language, [])
                        terms.local[language] = _clean([*terms.local[language], *words], set())[:6]
        banned = {normalize(word) for word in terms.avoid}
        terms.synonyms = [word for word in _clean(terms.synonyms, banned) if normalize(word) != normalize(terms.en)]
        resolved.append(terms)
    return resolved


def all_names(terms: ClassTerms) -> list[str]:
    names = [terms.en, *terms.synonyms, terms.name.replace("_", " ")]
    for words in terms.local.values():
        names.extend(words)
    return names


def match_label(label: str, terms_list: list[ClassTerms]) -> str | None:
    """Map a source label to exactly one requested class, by exact normalized name only.

    Substring matches are deliberately rejected: 'motorcycle helmet' is not a motorcycle.
    """
    wanted = variants(label)
    if not wanted or re.fullmatch(r"(id )?\d+", normalize(label)):
        return None
    hits = []
    for terms in terms_list:
        names = set().union(*(variants(name) for name in all_names(terms)))
        avoid = set().union(*(variants(name) for name in terms.avoid)) if terms.avoid else set()
        if wanted & names and not wanted & avoid:
            hits.append(terms.name)
    return hits[0] if len(hits) == 1 else None


def map_labels(labels: Iterable[str], terms_list: list[ClassTerms]) -> dict[str, str]:
    """Source label -> requested class for every label that matches."""
    return {label: target for label in dict.fromkeys(labels)
            if (target := match_label(label, terms_list))}


def mentions(text: str, terms: ClassTerms) -> bool:
    """True when the text names the class as whole words (used as weak evidence only)."""
    haystack = f" {normalize(text)} "
    return any(f" {form} " in haystack for name in all_names(terms) for form in variants(name)
               if len(form) > 2)


def registry_queries(terms_list: list[ClassTerms], task_type: str, platform: str, limit: int = 10) -> list[str]:
    """English queries for dataset registries. Kaggle is full-text, so add the task word."""
    task_word = TASK_WORDS.get(task_type, ("dataset",))[0]
    queries: list[str] = []
    for terms in terms_list:
        names = [terms.en, *terms.synonyms[:2]]
        if platform == "kaggle":
            queries += [f"{name} {task_word}" for name in names]
            queries += [f"{word} {task_word}" for word in terms.context[:1]]
        else:
            queries += names + terms.context[:2]
    return _dedupe(queries)[:limit]


def image_queries(terms_list: list[ClassTerms], limit: int = 8) -> list[str]:
    """Queries for photo search engines: English plus local names, which find local subjects."""
    queries: list[str] = []
    for terms in terms_list:
        queries.append(terms.en)
        for words in terms.local.values():
            queries.extend(words[:2])
        queries.extend(terms.synonyms[:1])
    return _dedupe(queries)[:limit]


def has_avoided_sense(text: str, terms_list: list[ClassTerms]) -> bool:
    haystack = f" {normalize(text)} "
    return any(f" {normalize(word)} " in haystack for terms in terms_list for word in terms.avoid)


def _dedupe(values: Iterable[str]) -> list[str]:
    seen, result = set(), []
    for value in values:
        key = normalize(value)
        if key and key not in seen:
            seen.add(key)
            result.append(value.strip())
    return result
