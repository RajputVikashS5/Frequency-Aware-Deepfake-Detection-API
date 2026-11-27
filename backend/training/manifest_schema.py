"""Version 2 dataset manifest column and value definitions."""

REQUIRED_COLUMNS = (
    "path",
    "label",
    "label_name",
    "task",
    "dataset",
    "dataset_version",
    "source",
    "access_terms",
    "acquired_on",
    "role",
    "group_key",
    "group_key_quality",
)

OPTIONAL_COLUMNS = (
    "width",
    "height",
    "format",
    "sha256",
    "generator_or_method",
    "compression_note",
)

TASKS = frozenset({"ai_generated_vs_real", "face_manipulation"})
ROLES = frozenset({"train", "val", "test", "external"})
GROUP_KEY_QUALITIES = frozenset({"real", "unavailable"})
COMPUTED_COLUMNS = ("width", "height", "format", "sha256")
