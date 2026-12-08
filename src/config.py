"""Project paths, dataset schema, and class definitions for NSL-KDD."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"

TRAIN_FILENAME = "KDDTrain+.txt"
TEST_FILENAME = "KDDTest+.txt"

FEATURE_COLUMNS: tuple[str, ...] = (
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
)

CATEGORICAL_COLUMNS: tuple[str, ...] = ("protocol_type", "service", "flag")
NUMERIC_COLUMNS: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMNS if col not in CATEGORICAL_COLUMNS
)

RAW_LABEL_COLUMN = "raw_label"
DIFFICULTY_COLUMN = "difficulty"
ALL_RAW_COLUMNS: tuple[str, ...] = (
    *FEATURE_COLUMNS,
    RAW_LABEL_COLUMN,
    DIFFICULTY_COLUMN,
)

BENIGN_LABEL = "BENIGN"
ATTACK_LABEL = "ATTACK"
CLASS_NAMES: tuple[str, str] = (BENIGN_LABEL, ATTACK_LABEL)
RANDOM_STATE = 42


# ---------------------------------------------------------------------------
# Multi-class attack taxonomy (NSL-KDD -> 5 standard classes)
# ---------------------------------------------------------------------------
NORMAL = "Normal"
DOS = "DoS"
PROBE = "Probe"
R2L = "R2L"
U2R = "U2R"

MULTICLASS_LABELS: tuple[str, ...] = (NORMAL, DOS, PROBE, R2L, U2R)

# raw NSL-KDD label -> attack category
RAW_LABEL_TO_CATEGORY: dict[str, str] = {
    # Normal
    "normal": NORMAL,
    # DoS
    "back": DOS,
    "land": DOS,
    "pod": DOS,
    "neptune": DOS,
    "smurf": DOS,
    "teardrop": DOS,
    # Probe
    "ipsweep": PROBE,
    "nmap": PROBE,
    "portsweep": PROBE,
    "satan": PROBE,
    # R2L
    "ftp_write": R2L,
    "guess_passwd": R2L,
    "imap": R2L,
    "multihop": R2L,
    "phf": R2L,
    "spy": R2L,
    "warezclient": R2L,
    "warezmaster": R2L,
    # U2R
    "buffer_overflow": U2R,
    "loadmodule": U2R,
    "perl": U2R,
    "rootkit": U2R,
}

# Recommended network control / mitigation action per attack category
MITIGATION_ACTIONS: dict[str, str] = {
    NORMAL: "No action required — benign traffic.",
    DOS: "Rate-limit the source IP and drop flood/SYN packets at the firewall or IDS inline policy.",
    PROBE: "Block the scanning source IP on the firewall; close unused ports and enable port-scan detection alerts.",
    R2L: "Disable/rotate compromised credentials, enforce MFA, and apply account lockout after repeated failed logins.",
    U2R: "Isolate the affected host, revoke privileged/sudo access, and patch the exploited vulnerability immediately.",
}

RECOMMENDED_CONTROL: dict[str, str] = {
    NORMAL: "Monitor",
    DOS: "Rate-limit / drop flood packets",
    PROBE: "Block source IP on firewall",
    R2L: "Rotate credentials + enforce MFA",
    U2R: "Isolate host + revoke privileges",
}


def map_raw_label_to_category(raw_label: str) -> str:
    """Map a raw NSL-KDD label to one of the five attack categories."""
    return RAW_LABEL_TO_CATEGORY.get(str(raw_label).strip().lower(), U2R)


def is_intrusion(category: str) -> bool:
    """Return True if the category represents an attack (anything but Normal)."""
    return category != NORMAL


def mitigation_for(category: str) -> str:
    """Return the recommended network control / mitigation action for a category."""
    return MITIGATION_ACTIONS.get(category, "Review traffic manually and apply default deny policy.")


def control_for(category: str) -> str:
    """Return a short recommended control label for a category."""
    return RECOMMENDED_CONTROL.get(category, "Review")
