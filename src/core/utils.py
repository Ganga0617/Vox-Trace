from pathlib import Path
from src.core.config import ALLOWED_FORMATS, MAX_FILE_SIZE_MB

def validate_audio_file(file_path: str) -> tuple:
    """Validates audio file before processing."""
    path = Path(file_path)
    
    if not path.exists():
        return False, "File not found."
    
    if path.suffix.lower() not in ALLOWED_FORMATS:
        return False, f"Unsupported format. Use {ALLOWED_FORMATS}"
    
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({size_mb:.1f}MB). Max: {MAX_FILE_SIZE_MB}MB"
    
    return True, ""

def get_confidence_band(confidence: float) -> str:
    """Converts probability to human-readable band."""
    if confidence >= 0.90:
        return "CONFIDENT"
    elif confidence >= 0.70:
        return "LIKELY"
    return "UNCERTAIN"