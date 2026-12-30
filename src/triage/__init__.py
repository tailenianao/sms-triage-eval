"""Cost-sensitive SMS triage and domain-shift evaluation toolkit."""

__version__ = "1.0.0"

from .data import deduplicate_messages, load_uci_sms, normalize_for_dedup, stratified_split
from .evaluate import bayes_cost_threshold, classification_report_dict, sweep_thresholds
from .models import GDLogisticClassifier, build_nb_pipeline, explain_message

__all__ = [
    "__version__",
    "normalize_for_dedup",
    "load_uci_sms",
    "deduplicate_messages",
    "stratified_split",
    "build_nb_pipeline",
    "GDLogisticClassifier",
    "explain_message",
    "bayes_cost_threshold",
    "classification_report_dict",
    "sweep_thresholds",
]
