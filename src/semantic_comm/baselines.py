"""Status notes for the conventional image-transmission baseline."""

JPEG_LDPC_NOTE = (
    "Preferred baseline: JPEG plus a real LDPC channel code. If LDPC is unavailable, "
    "label JPEG plus a threshold-based block-error model as an approximation; "
    "do not report it as LDPC."
)


def jpeg_ldpc_status():
    return "not implemented: " + JPEG_LDPC_NOTE
