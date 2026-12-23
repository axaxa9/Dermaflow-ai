"""Condition names shared by the router, vision agent, enricher and search filter.
Everyone uses these exact keys, so the Pinecone filter always matches."""

CONDITIONS = [
    "acne",
    "rosacea",
    "eczema",
    "psoriasis",
    "contact_dermatitis",
    "seborrheic_dermatitis",
    "fungal_infection",
    "urticaria",
    "melasma",
    "vitiligo",
    "skin_cancer",
    "other",
]

# Filename stem -> condition key (only used as a fallback hint for the enricher).
FILENAME_HINTS = {
    "eczema": "eczema",
    "psoriasis": "psoriasis",
    "rosacea": "rosacea",
    "acne": "acne",
    "contact": "contact_dermatitis",
    "dermatitis": "contact_dermatitis",
}

# Ingredient "good_for" phrases -> condition keys.
INGREDIENT_CONDITION_HINTS = {
    "acne": "acne",
    "rosacea": "rosacea",
    "eczema": "eczema",
    "psoriasis": "psoriasis",
    "hyperpigmentation": "melasma",
    "melasma": "melasma",
}


def conditions_from_filename(stem: str) -> list[str]:
    s = stem.lower()
    found = [c for k, c in FILENAME_HINTS.items() if k in s]
    return sorted(set(found)) or ["other"]
