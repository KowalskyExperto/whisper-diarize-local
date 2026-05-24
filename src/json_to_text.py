import json
import os
import sys

def convert_json_to_text(input_file):
    if not os.path.exists(input_file):
        print(f"Error: El archivo {input_file} no existe.")
        return

    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error al leer el JSON: {e}")
        return

    # Extraer metadatos
    metadata = data.get("metadata", {})
    filename = metadata.get("file", "Desconocido")
    duration = metadata.get("duration_seconds", 0)
    
    # Extraer segmentos
    segments = data.get("transcription", {}).get("segments", [])
    
    # 1. Ordenar segmentos por tiempo de inicio (Whisper a veces los desordena)
    # Algunos timestamps vienen como "00:00:00.000", los ordenamos alfabéticamente
    # ya que el formato HH:MM:SS.mmm lo permite.
    segments.sort(key=lambda x: x["timestamp_start"])

    # 2. Generar el nombre de salida
    output_file = f"{os.path.splitext(input_file)[0]}.txt"

    with open(output_file, 'w', encoding='utf-8') as out:
        # Cabecera del reporte legal
        out.write("="*60 + "\n")
        out.write(f"REPORTE DE TRANSCRIPCIÓN LEGAL\n")
        out.write("="*60 + "\n")
        out.write(f"Archivo Original: {filename}\n")
        out.write(f"Duración: {int(duration // 60)}m {int(duration % 60)}s\n")
        out.write(f"Dispositivo de Procesamiento: {metadata.get('device', 'cpu').upper()}\n")
        out.write("-" * 60 + "\n\n")

        if not segments:
            out.write("[No se encontraron segmentos de transcripción]\n")
            return

        # 3. Procesar y fusionar segmentos del mismo orador seguidos
        current_speaker = None
        current_text = []
        start_time = None
        end_time = None

        for seg in segments:
            speaker = seg["speaker"]
            text = seg["text"].strip()
            
            # Omitir segmentos vacíos
            if not text:
                continue

            if speaker == current_speaker:
                # Mismo orador, acumulamos texto
                current_text.append(text)
                end_time = seg["timestamp_end"]
            else:
                # Nuevo orador, escribimos el anterior si existe
                if current_speaker is not None:
                    out.write(f"[{start_time}] {current_speaker}:\n")
                    out.write(f"{' '.join(current_text)}\n\n")
                
                # Reiniciamos para el nuevo
                current_speaker = speaker
                current_text = [text]
                start_time = seg["timestamp_start"]
                end_time = seg["timestamp_end"]

        # Escribir el último bloque
        if current_speaker is not None:
            out.write(f"[{start_time}] {current_speaker}:\n")
            out.write(f"{' '.join(current_text)}\n\n")

    print(f"[+] Conversión completada.")
    print(f"[+] Archivo de texto generado: {output_file}")

if __name__ == "__main__":
    target = "audio_legal.json"
    if len(sys.argv) > 1:
        target = sys.argv[1]
    
    convert_json_to_text(target)
