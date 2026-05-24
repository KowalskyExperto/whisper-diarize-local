# Whisper Diarize Local (AMD ROCm Edition)

Este sistema está optimizado para transcribir grabaciones y reuniones de trabajo de forma completamente local y privada, utilizando la potencia de la GPU **AMD Radeon RX 7800XT** (RDNA3). Su objetivo principal es realizar una **diarización de oradores** de alta precisión (separar e identificar quién habla en cada momento) para posteriormente procesar el diálogo y consumirlo de forma segura en un LLM local.

## 📁 Estructura del Proyecto

El proyecto está organizado de la siguiente manera:
```
├── src/                      # Código fuente principal
│   ├── transcribe_legal.py   # Transcripción y Diarización
│   └── json_to_text.py       # Conversor de JSON a reporte TXT
├── utils/                    # Herramientas de diagnóstico de GPU y ROCm
│   ├── debug_rocm.py         # Diagnóstico detallado de compatibilidad
│   └── test_gpu_override.py  # Prueba de aceleración y override
├── data/                     # Archivos de datos
│   ├── inputs/               # Audios a transcribir (ej. audio.mp3)
│   └── outputs/              # Archivos generados (JSON y reportes TXT)
├── logs/                     # Registro de ejecución
│   └── transcribe.log        # Historial de logs
├── .env                      # Variables de entorno (Hugging Face Token)
└── README.md                 # Esta documentación
```

## 🛠 Requisitos Previos

1. **Drivers:** Tener instalado ROCm (versión 6.0+) en tu sistema Linux (Arch Linux recomendado).
2. **Permisos:** Tu usuario debe estar en los grupos `render` y `video`.
   ```bash
   sudo usermod -aG render,video $USER
   ```
3. **Modelos Gated:** Debes aceptar los términos de uso en Hugging Face para estos modelos:
   - [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1)
   - [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0)

## 🚀 Instalación

> [!IMPORTANT]
> **Requisito crítico para GPUs AMD (ROCm):** 
> Si instalas PyTorch sin especificar el índice de ROCm, se instalará la versión estándar compilada para NVIDIA CUDA o CPU por defecto. Esto provocará que el sistema no detecte tu GPU y delegue todo el procesamiento a la CPU.
> 
> Asegúrate de forzar la reinstalación usando la URL oficial de la rueda de ROCm de PyTorch.

Usando el gestor de paquetes `uv` (recomendado):

```bash
# 1. Crear el entorno virtual e instalar Torch con soporte específico para AMD ROCm 6.2
uv venv
source .venv/bin/activate
uv pip install --force-reinstall torch torchaudio --index-url https://download.pytorch.org/whl/rocm6.2

# 2. Instalar dependencias del proyecto
uv pip install transformers accelerate optimum pyannote.audio tqdm librosa python-dotenv
```

## ⚙️ Configuración

Crea un archivo `.env` en la raíz del proyecto con tu token de Hugging Face:
```env
API_KEY_HF=tu_token_aqui
```

## 📋 Uso del Sistema

El proceso se realiza ejecutando los scripts desde la raíz del proyecto:

### Paso 1: Transcripción y Diarización
Genera un archivo JSON con toda la metadata, timestamps y oradores. Utiliza **Beam Search (5 pasadas)** para máxima precisión.

```bash
python src/transcribe_legal.py data/inputs/audio.mp3
```
*Esto generará el archivo `data/inputs/audio_legal.json`.*

### Paso 2: Generar Reporte de Texto
Convierte el JSON en un formato de texto plano legible, agrupando diálogos y formateando timestamps. Puedes mover el JSON a `data/outputs/` para mantener el orden.

```bash
python src/json_to_text.py data/outputs/audio_legal.json
```
*Esto generará el reporte formateado `data/outputs/audio_legal.txt`.*

## 🔍 Diagnóstico e Inferencia GPU
Si tienes dudas sobre si tu GPU AMD Radeon está siendo aprovechada por ROCm, puedes ejecutar los scripts de diagnóstico:

```bash
# Ejecutar verificación completa de ROCm y grupos de usuario
python utils/debug_rocm.py

# Probar la detección básica de CUDA con el override de GPU
python utils/test_gpu_override.py
```

## 💡 Notas Técnicas
- **GPU Override:** El script fuerza `HSA_OVERRIDE_GFX_VERSION=11.0.0` para asegurar que ROCm reconozca la RX 7800XT.
- **Memoria:** Si tienes errores de VRAM, reduce el tamaño de batch en el comando: `--batch 8`.
- **Hallucinaciones:** El script incluye un filtro de silencio y penalización de repetición para evitar errores comunes de Whisper.

