import json
import sys
from pathlib import Path

# Add project root to sys.path so 'src' can be imported
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.core.provenance_reader import inspect_provenance
from src.core.diarizer import diarize_speakers

audio_path = sys.argv[1]

print("\n=== PROVENANCE HEADER & SPECTRAL SCAN ===")
prov = inspect_provenance(audio_path)
print(json.dumps(prov, indent=2))

print("\n=== TWO-SPEAKER DIARIZATION RESULT ===")
diar = diarize_speakers(audio_path)
print(json.dumps(diar, indent=2))