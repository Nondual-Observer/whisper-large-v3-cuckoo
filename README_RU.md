> **Единый движок:** **[Cuckoo Engine v3.0.0 (libsph)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** запускает все ранее выпущенные контейнеры `.sph` (LLM и ASR поколений v1/v2/v3/v4) без переконвертации на Linux CUDA 12.4, macOS Apple Metal, Linux CPU и Windows x64. Подробнее в [инструкции по переходу](https://github.com/Nondual-Observer/cuckoo-runtime/blob/main/docs/MIGRATION_V1_V2_TO_V3.md).

# Whisper-Large-v3 Cuckoo 4-8-8 (5.0 bpw · openai/whisper-large-v3, 0,90 ГБ)

[![Cuckoo Runtime](https://img.shields.io/badge/Runtime-v3.0.0-blue.svg)](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25117205.svg)](https://doi.org/10.5281/zenodo.25117205) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0)** · **[Веса на Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[Спецификация .sph](docs/SPH_V30_WHISPER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0)  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) (`whisper_large_v3_cuckoo.sph`) · **DOI релиза:** [10.5281/zenodo.25117205](https://doi.org/10.5281/zenodo.25117205)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007.

Whisper-Large-v3 Cuckoo переводит полную модель распознавания речи openai/whisper-large-v3 (1,54 млрд параметров, 100 языков) в единый автономный сферический контейнер (`whisper_large_v3_cuckoo.sph`, схема Cuckoo 4-8-8 с честной битностью 5,02 bpw) без дообучения. Внутри файла упакованы веса, нормы, мел-фильтры и словарь токенов, а исполнение идёт через единый [Cuckoo Engine v3.0.0](https://github.com/Nondual-Observer/cuckoo-runtime/releases/tag/v3.0.0) (срез 6ccfdc6, C11 ABI v1.7 на 213 символов) через `include/sph/*.h`, `cuckoo_asr` и `python/cuckoo_engine.py`. Подробный разбор и полные протоколы приведены в [основной статье релиза](article/ARTICLE_RU.md).

![Спецификации моделей: 16-bit, 4-bit и Cuckoo](cards/card_whisper_cuckoo_01_specs_ru.png)

- **Память на едином пространстве (CPU и MLX Metal):** на одном ядре CPU x86 процесс целиком с весами (0,90 ГБ) укладывается в 1,16 ГБ ОЗУ против 3,34 ГБ у 16-bit. На Apple M1 Max стартовый процесс снижается с 4,11 до 1,54 ГБ, а на 44-часовом прогоне чистая видеопамять держится на 1,20 – 1,24 ГБ против 6,66 ГБ у 16-bit и 1,70 – 2,77 ГБ у 4-bit.

![Рабочая память на CPU и MLX Metal (RU)](cards/card_whisper_cuckoo_02_memory_ru.png)

- **Видеопамять в CUDA (Python и C++):** на NVIDIA Tesla T4 нативный движок CUDA C++17 занимает 1,41 ГБ VRAM против 3,53 ГБ у 16-bit на C++, а Python-версия Triton обходится в 1,66 ГБ против 9,30 ГБ у 16-bit PyTorch.

![Видеопамять в CUDA: Python и C++ (RU)](cards/card_whisper_cuckoo_02b_memory_cuda_ru.png)

- **Скорость относительно базовых сборок (GPU и CPU):** в CUDA нативный движок C++17 работает в 3,8 раза быстрее 16-bit и в 2,8 раза быстрее 4-bit, а Python-версия быстрее обоих Python-аналогов в 7 раз при холодной загрузке более чем в 100 раз быстрее 16-bit (0,86 с вместо 92,4 с). На Apple M1 Max сборка на 23% быстрее 16-bit и на 19% быстрее 4-bit на коротких клипах и быстрее на 9 – 23% на полных английских сплитах.

![Скорость GPU (RU)](cards/card_whisper_cuckoo_03_speed_gpu_ru.png)

На одном физическом ядре CPU x86 без видеокарты и без Python сборка Cuckoo работает в 4,3 раза быстрее 16-bit и в 2,4 раза быстрее 4-bit, выходя на реальное время на двух ядрах.

![Скорость чистого CPU (RU)](cards/card_whisper_cuckoo_04_speed_cpu_ru.png)

- **Полные бенчмарки на 22 052 записях (100% сплиты, 0% обрывов):** на одном оборудовании Apple Silicon сопоставлены все три сборки в режиме beam = 1. На длинном аудио Meanwhile (>30 с) Cuckoo держит паритет с 16-bit без единой петли и допускает на 21% меньше ошибок, чем 4-bit.

![Meanwhile: длинное аудио >30 с (RU)](cards/card_whisper_cuckoo_05a_meanwhile_ru.png)

На шумной речи с акцентами в LibriSpeech test-other сборка снижает ошибки на 11 – 12% относительно обеих базовых сборок при двукратном снижении лишних вставок.

![LibriSpeech test-other: шум и акценты (RU)](cards/card_whisper_cuckoo_05b_ls_other_ru.png)

На корпоративных звонках Earnings-22 Cuckoo сокращает число повторов в 4 – 7 раз при более низкой общей доле ошибок.

![Earnings-22: деловые звонки (RU)](cards/card_whisper_cuckoo_05c_earnings22_ru.png)

## Сводка полных бенчмарков (22 052 записи, 43,8 часа, beam = 1)

| Набор (100% сплита) | 16-bit ↓ | 4-bit ↓ | **Cuckoo ↓** |
| :--- | :---: | :---: | :---: |
| Meanwhile (длинные >30 с) | 5,20% | 6,52% | **5,17%** |
| LibriSpeech test-other (шум) | 4,03% | 4,00% | **3,56%** |
| Earnings-22 (звонки) | 11,68% | 12,06% | **11,04%** |
| LibriSpeech test-clean | н/д | 2,05% | **1,75%** |
| VoxPopuli (EN) | 8,61% (HF) | н/д | **7,51%** |
| AMI-Cleaned (EN) | **13,63%** (HF) | н/д | 15,12% |
| FLEURS (DE / ES / FR) | н/д | н/д | 6,04% / 4,28% / 7,06% |
| FLEURS (ZH / JA, CER) | н/д | н/д | 6,57% / 4,77% |

*Жадное декодирование (beam = 1) с официальной нормализацией Whisper и циклом сдвига 30-секундных окон по меткам времени на 100% сплитах (Meanwhile 64, LibriSpeech test-other 2 939, Earnings-22 2 741, test-clean 2 620, VoxPopuli 1 842, AMI-Cleaned 7 805, FLEURS DE/ES/FR 2 446 по WER, FLEURS ZH/JA 1 595 по CER); на всём объёме зафиксировано 0% обрывов, а число петель у 16-bit / 4-bit / Cuckoo составило 0 / 1 / 0 на Meanwhile, 4 / 7 / 1 на Earnings-22, 1 у Cuckoo на AMI-Cleaned и 0 на остальных сплитах. Полные условия замеров приведены в [статье](article/ARTICLE_RU.md) и [`self_reported_metrics.json`](verification/self_reported_metrics.json).*

## Open ASR Leaderboard v1.18.2 (9 открытых сплитов, 71 274 записи, 162,8 часа)

| Сплит Open ASR (100%) | **Cuckoo WER ↓** | Скорость (x RT) ↑ |
| :--- | :---: | :---: |
| AMI-Cleaned | 15,12% | 12,1x (M1 Max) |
| GigaSpeech-Cleaned | 8,92% | 21,3x (T4) |
| VoxPopuli-Cleaned-AA | 2,90% | 27,9x (T4) |
| Earnings-22-Cleaned-AA | 8,90% | 27,2x (T4) |
| SPGISpeech | 3,18% | 25,3x (T4) |
| URGENT 2024 (шум) | 14,27% | 23,8x (T4) |
| URGENT 2024 Clean | 6,23% | 24,1x (T4) |
| Monsoon (Indian EN) | 4,19% | 27,3x (T4) |
| VoiceCodeBench (35 – 123 с) | 9,86% | 29,6x (T4) |
| **Среднее по 8 сплитам** | **7,96%** | **21,3 – 27,9x (T4)** |
| **Среднее по 9 сплитам** | **8,17%** | **21,3 – 29,6x (T4)** |

*Скорость в едином движке Cuckoo Runtime v0.2.3 (одиночный клип): на NVIDIA Tesla T4 достигается 4,61x RT на полных 30 с (побитовый паритет к FP32 внутри `.sph`) и 10,45x RT на коротких клипах с отсечением тишины Pi_0, а на Apple M1 Max Metal скорость составляет 3,29x RT (`benchmarks/t4_5model_turbo_report.json`). Значения 21,3 – 29,6x RT на Tesla T4 в таблице Open ASR выше измерены на более раннем отдельном пакетном CUDA-движке (v1.4.0-pre, батч B = 128 – 256); перенос мультиклипового батчинга GPU для Whisper в единый `cuckoo-runtime` запланирован для следующего релиза.*

*Нативный отдельный CUDA C++17 на NVIDIA Tesla T4 (1,22 – 1,29 ГБ видеопамяти; AMI-Cleaned на Apple M1 Max MLX), жадное декодирование (beam = 1) с официальной английской нормализацией Open ASR и 0% обрывов на 71 274 записях и 162,79 ч аудио (AMI 7 805 / 8,70 ч / 1 петля; GigaSpeech 18 757 / 35,14 ч / 8 петель; VoxPopuli 628 / 1,98 ч / 0 петель; Earnings-22 341 / 1,92 ч / 0 петель; SPGISpeech 39 341 / 100,00 ч / 14 петель; URGENT шум 1 000 / 1,92 ч / 0 петель; URGENT Clean 1 000 / 1,92 ч / 0 петель; Monsoon 2 102 / 5,62 ч / 4 петли; VoiceCodeBench 300 / 5,59 ч / 0 петель; всего 27 петель). Суммарный охват по всем 19 уникальным полным сплитам обеих таблиц составляет 85 521 запись (197,9 часа аудио) без единого обрыва.*

## Контейнер весов и готовый бинарный SDK (Cuckoo Engine v3.0.0)

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `whisper_large_v3_cuckoo.sph` | Автономный контейнер Cuckoo 4-8-8 (5,02 bpw, мел-фильтры + словарь внутри) | 0,90 ГБ (967 932 186 байт) | `36574025771f91932db6085b11e58cce48bcecfe617a57d3357ae8cc6bde9d84` |
| `config.json` | Метаданные Hugging Face и `quantization_passport` | 1,2 КБ | см. `SHA256SUMS.txt` |
| [cuckoo-engine-bin-linux-x86_64-cuda.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cuda.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CUDA 12.4 static (sm_75 – sm_90, glibc 2.35) | 35,74 МБ (35 743 054 Б) | `42d12995ab98c6ebf3b78e02f247dda2386c6881ca440717ee227ea8eb740c47` |
| [cuckoo-engine-bin-macos-arm64-metal.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-macos-arm64-metal.tar.gz) | Cuckoo Engine v3.0.0 macOS arm64 Apple Metal (M1 – M4) + NEON CPU | 2,02 МБ (2 024 167 Б) | `ecfb2774e95eaca3aab43766aff48bb1925e96308e28fee505344bae8c9cefeb` |
| [cuckoo-engine-bin-linux-x86_64-cpu.tar.gz](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-linux-x86_64-cpu.tar.gz) | Cuckoo Engine v3.0.0 Linux x86-64 CPU (glibc 2.35, AVX-512 / AVX2 / scalar) | 1,84 МБ (1 838 786 Б) | `7480b5479ee7aa64618ec50bc67885cad35d9745a4064e638d5003dc6c4830ec` |
| [cuckoo-engine-bin-windows-x86_64.zip](https://github.com/Nondual-Observer/cuckoo-runtime/releases/download/v3.0.0/cuckoo-engine-bin-windows-x86_64.zip) | Cuckoo Engine v3.0.0 Windows x64 MSVC 2022 CPU (AVX-512 / AVX2 / scalar) | 2,75 МБ (2 745 953 Б) | `239cc886d2ca1c31e8c40a4ab68e831ecfa5192d7b8fb2cdf597d470533828c9` |
## Готовый бинарный SDK и быстрый старт

- **Apple Silicon (Metal + NEON):** macOS с 8 – 16 ГБ ОЗУ, распакуйте архив cuckoo-engine-bin-macos-arm64-metal.tar.gz в папку репозитория либо укажите путь в переменной `CUCKOO_ENGINE_DIR`.
- **NVIDIA GPU (CUDA + AVX2):** Linux x86_64 от 4 ГБ VRAM, распакуйте архив cuckoo-engine-bin-linux-x86_64-cuda.tar.gz.
- **Чистый CPU (AVX2 / NEON, без GPU):** сборка и компилятор не нужны, распакуйте cuckoo-engine-bin-linux-x86_64-cpu.tar.gz (либо передайте `--backend cpu` на macOS ARM64), число потоков задаётся ключом `--threads`.

```bash
# 1. Скачать контейнер весов и конфиг с Hugging Face, распаковать бинарный SDK под платформу
huggingface-cli download Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo \
  whisper_large_v3_cuckoo.sph config.json --local-dir .
tar -xzf cuckoo-engine-bin-macos-arm64-metal.tar.gz
export CUCKOO_ENGINE_DIR="$PWD/cuckoo-engine-bin-macos-arm64-metal"

# 2. Автономная проверка целостности, ABI-самотест и модульные тесты (0 GPU, без внешних пакетов)
python3 verification/verify_repo_integrity.py
python3 run_whisper.py --self-test
python3 -O -m unittest discover -s tests -v

# 3. Прямой запуск C++17 CLI без Python (16 кГц моно WAV; режим turbo и полное усечение активного окна включены по умолчанию)
"$CUCKOO_ENGINE_DIR/bin/cuckoo_asr" --model whisper_large_v3_cuckoo.sph \
  --audio sample.wav --json

# 4. Python ctypes SDK без внешних зависимостей (python/cuckoo_engine.py)
python3 -c '
import sys; sys.path.insert(0, "python")
from cuckoo_engine import CuckooModel
with CuckooModel("whisper_large_v3_cuckoo.sph") as m, m.create_session(backend="auto") as s:
    r = s.transcribe_wav("sample.wav")
    print(r.backend_name, f"{r.rtfx:.1f}x RT:", r.text)
'

# 5. Полный CLI репозитория (MP3/M4A/WAV, автоопределение языка, VAD, субтитры SRT/VTT)
pip install -r requirements.txt
python3 run_whisper.py --sph whisper_large_v3_cuckoo.sph --audio sample.mp3 \
  --backend auto --lang auto --vad auto --srt sample.srt

# 6. Локальный OpenAI-совместимый HTTP-сервер (/v1/audio/transcriptions, /v1/audio/translations, /v1/models, /health)
python3 server_whisper.py --sph whisper_large_v3_cuckoo.sph --backend auto --port 8000 --vad auto
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=whisper-large-v3-cuckoo -F response_format=verbose_json

# 7. Воспроизведение полных бенчмарков (Open ASR и FLEURS)
python3 eval.py --dataset librispeech --split test.other --sph whisper_large_v3_cuckoo.sph
```

Флаг `--vad auto` отсекает длинную тишину и фоновый шум через Silero VAD (если установлен) либо встроенный спектральный детектор без внешних зависимостей. HTTP-сервер работает со стандартным OpenAI Python SDK при указании адреса http://127.0.0.1:8000/v1.

- `--turbo` (`compute="turbo"`, **включён по умолчанию**): активирует матричные блоки GPU половинной точности с накоплением в FP32, переупаковку весов, быстрые целочисленные ядра CPU и полное усечение активного окна `--pi0 full` сразу из коробки.
- `--no-pi0` (`--pi0 off` в `cuckoo_asr`): отключает усечение активного окна и считает полные 30 секунд.
- `--strict-fp32` (`compute="strict_fp32"`): эталонный побитовый режим полной точности FP32 для верификации.
- `--unload-encoder` и `--print-effective-config` (`s.effective_config()`): выгрузка кодировщика после аудиопрохода или вывод активных флагов в JSON.

## Содержимое репозитория

- `article/`: основная статья релиза ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `include/sph/` и `python/cuckoo_engine.py`: замороженные C11-заголовки ABI и Python ctypes SDK без зависимостей для бинарного рантайма `libsph_shared`.
- `run_whisper.py`, `server_whisper.py`, `eval.py` и `requirements.txt`: единый CLI, Python API, OpenAI-совместимый HTTP-сервер и скрипт оценки.
- `engine/vad.py`: встроенный спектральный детектор голосовой активности с опциональной поддержкой Silero VAD.
- `converter/`: скрипт сборки контейнера ([`convert_whisper_large_v3_to_sph.py`](converter/convert_whisper_large_v3_to_sph.py)).
- `tests/`: автономные модульные, ABI и математические тесты (`python3 -O -m unittest discover -s tests -v`).
- `cards/`, `docs/`, `verification/`: карточки RU/EN, [спецификация формата](docs/SPH_V30_WHISPER_SPEC.md), сертификат метрик и верификатор.

## Цитирование

```bibtex
@misc{zhuk2026whispercuckoo,
  author       = {Zhuk, Igor M.},
  title        = {Whisper-Large-v3 Cuckoo: Single-File 4-Bit Spherical Build for GPU and Pure CPU},
  year         = {2026},
  doi          = {10.5281/zenodo.25117205},
  url          = {https://doi.org/10.5281/zenodo.25117205}
}
```

## Поддержка исследования

Проект развивается как независимое открытое исследование. Поддержка идёт на вычислительные ресурсы и открытые проверки.

| Валюта | Сеть | Адрес |
| :--- | :--- | :--- |
| Bitcoin | BTC | `bc1qlaxsrum7fxpml57nsrtkjfkkxl5v3xtj4d0uxe` |
| USDT | TRC20 | `TM8U2EqVaT3tjvG6NyuKTqY4F5qc2A69Sy` |
| Ethereum | ETH | `0x4fFc68f0d55d19Fa5EBd5f6570a41E100aFe4a98` |

## Лицензия и патентное уведомление

Обёртки SDK, CLI-утилиты, формат `.sph`, конвертер и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010 и № 2026138007. Уведомление об исходной базовой модели openai/whisper-large-v3 (Apache-2.0) сохранено в [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
