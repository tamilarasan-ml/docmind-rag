"""Centralised DOCMIND PR-08 alert rule definitions.

These are approved initial requirements. They are not proof that
the corresponding monitoring sources or event instrumentation exist.
"""

ALERT_RULES = {
    "application_unavailable": {
        "threshold": 3,
        "window_seconds": 180,
        "severity": "SEV-1",
        "detection_mode": "consecutive_failures",
        "description": "Three consecutive failed health checks.",
        "check_interval_seconds": 60,
        "implementation_status": "pending_external_health_checker",
    },

    "authentication_failure": {
        "threshold": 5,
        "window_seconds": 300,
        "severity": "SEV-2",
        "detection_mode": "consecutive_failures",
        "description": "Five consecutive sign-in failures within five minutes.",
        "implementation_status": "pending_auth_instrumentation",
    },

    "pdf_processing_failure": {
        "threshold": 3,
        "window_seconds": 600,
        "severity": "SEV-2",
        "detection_mode": "sliding_window",
        "description": "Three PDF processing failures within ten minutes.",
        "implementation_status": "pending_event_integration",
    },

    "azure_openai_failure": {
        "threshold": 5,
        "window_seconds": 300,
        "severity": "SEV-2",
        "detection_mode": "sliding_window",
        "description": "Five failed Azure OpenAI requests within five minutes.",
        "implementation_status": "pending_event_integration",
    },

    "azure_search_failure": {
        "threshold": 5,
        "window_seconds": 300,
        "severity": "SEV-2",
        "detection_mode": "sliding_window",
        "description": "Five failed Azure AI Search retrieval requests within five minutes.",
        "implementation_status": "pending_event_integration",
    },

    "citation_grounding_regression": {
        "threshold": 2,
        "window_seconds": 0,
        "severity": "SEV-2",
        "detection_mode": "consecutive_evaluation_failures",
        "description": "Quality gate fails in two consecutive evaluation runs.",
        "implementation_status": "pending_evaluation_integration",
    },

    "security_isolation_incident": {
        "threshold": 1,
        "window_seconds": 0,
        "severity": "SEV-1",
        "detection_mode": "immediate_confirmed_incident",
        "description": "One confirmed cross-user data exposure or security compromise.",
        "implementation_status": "pending_confirmed_incident_integration",
    },
}


def get_alert_rules():
    """Return a copy of the centralised alert rule definitions."""
    return {
        event_type: rule.copy()
        for event_type, rule in ALERT_RULES.items()
    }