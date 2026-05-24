import os
import sys

# --- SOLUCIÓN PARA TORCHCODEC ROTO EN ARCH LINUX ---
# Forzamos a que Python crea que torchcodec no está instalado para evitar el crash.
sys.modules['torchcodec'] = None

# --- CONFIGURACIÓN ROCM PARA AMD RDNA3 (RX 7800XT) ---
# Estas variables deben definirse ANTES de importar torch
os.environ["HSA_OVERRIDE_GFX_VERSION"] = "11.0.0"
os.environ["ROC_VISIBLE_DEVICES"] = "0"

import json
import torch
import argparse
import warnings
from datetime import timedelta
from tqdm import tqdm
from transformers import pipeline, AutoModelForSpeechSeq2Seq, AutoProcessor
from pyannote.audio import Pipeline
import librosa
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

# Desactivar advertencias innecesarias
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*torch_dtype.*")

class LegalTranscriber:
    def __init__(self, model_id="openai/whisper-large-v3-turbo", hf_token=None):
        # Prioridad de token: 1. Argumento CLI, 2. Variable de entorno API_KEY_HF o HF_TOKEN
        self.hf_token = hf_token or os.getenv("API_KEY_HF") or os.getenv("HF_TOKEN")
        
        # Detección de GPU con soporte ROCm
        if torch.cuda.is_available():
            self.device = "cuda"
            self.dtype = torch.float16
            print(f"[*] GPU AMD Detectada: {torch.cuda.get_device_name(0)}")
        else:
            self.device = "cpu"
            self.dtype = torch.float32
            print("[!] ADVERTENCIA: No se detectó GPU AMD (ROCm). Usando CPU.")
            print("    Si tienes una 7800XT, asegúrate de haber instalado torch-rocm:")
            print("    uv pip install --force-reinstall torch --index-url https://download.pytorch.org/whl/rocm6.2")

        print(f"[*] Cargando Whisper ({model_id}) en {self.device.upper()}...")
        
        try:
            # Configuración optimizada
            self.pipe = pipeline(
                "automatic-speech-recognition",
                model=model_id,
                torch_dtype=self.dtype,
                device=self.device,
                model_kwargs={"attn_implementation": "sdpa"},
            )
            print("[+] Whisper cargado correctamente.")
        except Exception as e:
            print(f"[!] Error cargando Whisper: {e}")
            sys.exit(1)
        
        # Diarización
        self.diarization_pipeline = None
        if self.hf_token:
            print("[*] Cargando Diarización (Pyannote 3.1)...")
            try:
                self.diarization_pipeline = Pipeline.from_pretrained(
                    "pyannote/speaker-diarization-3.1",
                    token=self.hf_token
                )
                if self.diarization_pipeline:
                    self.diarization_pipeline.to(torch.device(self.device))
                    print("[+] Diarización lista.")
            except Exception as e:
                print(f"[!] Error en diarización: {e}")
        else:
            print("[!] Sin token de Hugging Face. Se omitirá la identificación de oradores.")

    def format_timestamp(self, seconds):
        if seconds is None: return "00:00:00.000"
        td = timedelta(seconds=float(seconds))
        total_seconds = int(td.total_seconds())
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        seconds_rem = total_seconds % 60
        ms = int(td.microseconds / 1000)
        return f"{hours:02}:{minutes:02}:{seconds_rem:02}.{ms:03}"

    def process(self, audio_path, batch_size=16):
        print(f"[*] Procesando: {os.path.basename(audio_path)}")
        
        try:
            # 1. Cargar audio
            print("[*] Cargando audio en memoria con librosa...")
            waveform, sr = librosa.load(audio_path, sr=16000)
            duration = len(waveform) / sr
            
            # 2. Transcripción Manual por Chunks (Optimizado para precisión legal)
            print(f"[*] Iniciando transcripción con parámetros de alta precisión (Beams: 5)...")
            
            chunk_size = 30 * sr
            transcript_segments = []
            full_text_parts = []

            for i in tqdm(range(0, len(waveform), chunk_size), desc="Transcribiendo"):
                chunk = waveform[i : i + chunk_size]
                start_offset = i / sr
                
                # Filtro de silencio simple: si el chunk es casi puro silencio, saltarlo
                if i > 0 and (chunk.max() < 0.005): 
                    continue

                # Generación con parámetros de alta calidad
                # Eliminamos 'prompt' porque no es soportado directamente en este pipeline
                result = self.pipe(
                    chunk, 
                    return_timestamps=True,
                    generate_kwargs={
                        "language": "spanish",
                        "task": "transcribe",
                        "num_beams": 5,           # Mayor precisión
                        "repetition_penalty": 1.2  # Evita bucles infinitos
                    }
                )
                
                if "chunks" in result:
                    for c in result["chunks"]:
                        ts = c.get("timestamp")
                        if ts:
                            c_start, c_end = ts
                            # Ajustar y validar timestamps
                            safe_start = float(c_start) if c_start is not None else 0.0
                            safe_end = float(c_end) if c_end is not None else (len(chunk) / sr)
                            
                            # Corrección de inversión (Whisper a veces falla en esto)
                            if safe_start > safe_end:
                                safe_start, safe_end = safe_end, safe_start

                            transcript_segments.append({
                                "timestamp": (safe_start + start_offset, safe_end + start_offset),
                                "text": c["text"].strip()
                            })
                
                full_text_parts.append(result["text"])

            # 3. Diarización
            speaker_map = []
            if self.diarization_pipeline:
                print("[*] Identificando oradores (Diarización)...")
                waveform_tensor = torch.from_numpy(waveform).unsqueeze(0).to(self.device)
                
                # En Pyannote 4.0+, el output puede ser un objeto 'DiarizeOutput'
                diarization_result = self.diarization_pipeline({"waveform": waveform_tensor, "sample_rate": sr})
                
                # Intentar obtener la anotación (Annotation)
                annotation = None
                if hasattr(diarization_result, "speaker_diarization"):
                    # Versión 4.0+
                    annotation = diarization_result.speaker_diarization
                elif hasattr(diarization_result, "itertracks"):
                    # Versión 3.x o estándar
                    annotation = diarization_result
                elif isinstance(diarization_result, dict):
                    # Algunos modelos específicos
                    annotation = diarization_result.get("annotation")

                if annotation:
                    for turn, _, speaker in annotation.itertracks(yield_label=True):
                        speaker_map.append({"start": turn.start, "end": turn.end, "speaker": speaker})
                else:
                    print(f"[!] No se pudo procesar el formato de salida de diarización: {type(diarization_result)}")

            # 4. Estructuración Final
            final_data = {
                "metadata": {
                    "file": os.path.basename(audio_path),
                    "device": self.device,
                    "duration_seconds": duration
                },
                "transcription": {
                    "full_text": " ".join(full_text_parts).strip(),
                    "segments": []
                }
            }

            print("[*] Alineando texto con oradores...")
            for seg in tqdm(transcript_segments, desc="Finalizando"):
                start, end = seg["timestamp"]
                speaker = "DESCONOCIDO"
                
                if speaker_map:
                    max_overlap = 0
                    for s in speaker_map:
                        # Calcular solapamiento entre el segmento de texto y el del orador
                        overlap = min(end, s["end"]) - max(start, s["start"])
                        if overlap > max_overlap:
                            max_overlap = overlap
                            speaker = s["speaker"]

                final_data["transcription"]["segments"].append({
                    "timestamp_start": self.format_timestamp(start),
                    "timestamp_end": self.format_timestamp(end),
                    "speaker": speaker,
                    "text": seg["text"].strip()
                })

            return final_data

        except Exception as e:
            print(f"[!] Error crítico: {e}")
            import traceback
            traceback.print_exc()
            return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file")
    parser.add_argument("--token", default=None)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()

    transcriber = LegalTranscriber(hf_token=args.token)
    result = transcriber.process(args.file, batch_size=args.batch)

    if result:
        output_file = f"{os.path.splitext(args.file)[0]}_legal.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=4)
        print(f"[+] Completado: {output_file}")

if __name__ == "__main__":
    main()
