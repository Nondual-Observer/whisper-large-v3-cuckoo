# Whisper-Large-v3 Cuckoo (openai/whisper-large-v3, 0,90 ГБ)

[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25117205.svg)](https://doi.org/10.5281/zenodo.25117205) [![License](https://img.shields.io/badge/License-Non--Commercial%20Research%20v1.0-orange.svg)](LICENSE)

**[English README](README.md)** · **[Статья (RU)](article/ARTICLE_RU.md)** · **[Article (EN)](article/ARTICLE_EN.md)** · **[Веса на Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo)** · **[Коллекция Cuckoo](https://huggingface.co/collections/Nondual-Observer/dot-cuckoo-data-free-4-bit-models-6b1d06c171bfb89b06c3bdc4)** · **[Спецификация .sph](docs/SPH_V30_WHISPER_SPEC.md)** · **[Датасеты и лицензии](DATASETS_AND_LICENSES.md)**

> **Автор:** И. М. Жук ([ORCID 0009-0003-1670-8388](https://orcid.org/0009-0003-1670-8388)) · **Базовая модель:** [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) (Apache-2.0)  
> **Веса:** [Hugging Face](https://huggingface.co/Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo) (`whisper_large_v3_cuckoo.sph`) · **DOI релиза:** [10.5281/zenodo.25117205](https://doi.org/10.5281/zenodo.25117205)  
> **Теория (ТНР):** [Том I: 2612.00140v1](https://hexagonmath.org/2612.00140v1) · [Том II: 2612.00141v1](https://hexagonmath.org/2612.00141v1) · [DOI: 10.5281/zenodo.23481643](https://doi.org/10.5281/zenodo.23481643)  
> **Лицензия:** Cuckoo Non-Commercial Research License v1.0 ([LICENSE](LICENSE)). **No patent license is granted for commercial use.**  
> **Патентные заявки РФ (ФИПС):** № 2026137954, № 2026137952, № 2026138012, № 2026138010, № 2026138007.

Whisper-Large-v3 Cuckoo переводит полную модель распознавания речи openai/whisper-large-v3 (1,54 млрд параметров, 100 языков) в один автономный 4-битный файл без дообучения. Внутри контейнера `whisper_large_v3_cuckoo.sph` упакованы веса, нормы, мел-фильтры и словарь токенов, а расчёты без 16-битной распаковки идут на Apple Silicon (MLX Metal), NVIDIA GPU (CUDA C++17 и Python Triton) и чистом CPU (C++17). Подробный разбор и полные протоколы приведены в [основной статье релиза](article/ARTICLE_RU.md).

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

*Нативный CUDA C++17 на NVIDIA Tesla T4 (1,22 – 1,29 ГБ видеопамяти; AMI-Cleaned на Apple M1 Max MLX), жадное декодирование (beam = 1) с официальной английской нормализацией Open ASR и 0% обрывов на 71 274 записях и 162,79 ч аудио (AMI 7 805 / 8,70 ч / 1 петля; GigaSpeech 18 757 / 35,14 ч / 8 петель; VoxPopuli 628 / 1,98 ч / 0 петель; Earnings-22 341 / 1,92 ч / 0 петель; SPGISpeech 39 341 / 100,00 ч / 14 петель; URGENT шум 1 000 / 1,92 ч / 0 петель; URGENT Clean 1 000 / 1,92 ч / 0 петель; Monsoon 2 102 / 5,62 ч / 4 петли; VoiceCodeBench 300 / 5,59 ч / 0 петель; всего 27 петель). Суммарный охват по всем 19 уникальным полным сплитам обеих таблиц составляет 85 521 запись (197,9 часа аудио) без единого обрыва.*

## Файл весов

| Файл | Назначение | Точный размер | SHA-256 |
| :--- | :--- | ---: | :--- |
| `whisper_large_v3_cuckoo.sph` | Автономный 4-битный контейнер | 0,90 ГБ (967 932 186 байт) | `458ebfed2f6aa6bbc9d7296cedaac6553bcdac83fcc0ee3a8a668b5f0eca06ca` |
| `config.json` | Метаданные Hugging Face и паспорт архитектуры | 0,9 КБ | см. `SHA256SUMS.txt` |

## Движки и быстрый старт

- **Apple Silicon (MLX Metal):** macOS с 8 – 16 ГБ ОЗУ, `pip install -r requirements-mlx.txt`, прямые Metal-ядра.
- **NVIDIA GPU (CUDA C++17 или PyTorch Triton):** Linux или Windows от 4 ГБ VRAM, сборка `CMakeLists.txt` с CUDA Toolkit либо `pip install -r requirements-cuda.txt`.
- **Чистый CPU (C++17, без GPU):** без Python, сборка через CMake для x86_64 (AVX2) и ARM64, выбор потоков `-t`.

```bash
# 1. Скачать контейнер весов и конфиг с Hugging Face
huggingface-cli download Nondual-Observer/Whisper-Large-v3-DOT-Cuckoo \
  whisper_large_v3_cuckoo.sph config.json --local-dir .

# 2. Автономная проверка целостности и модульных тестов (0 GPU)
python3 verification/verify_repo_integrity.py
python3 -m unittest discover -s tests -v

# 3. Запуск на GPU (автовыбор MLX Metal или CUDA C++17 / Triton; --vad auto отсекает тишину и шум)
python3 run_whisper.py --sph whisper_large_v3_cuckoo.sph --audio sample.mp3 --lang auto --vad auto --srt sample.srt

# 4. Локальный OpenAI-совместимый HTTP-сервер (/v1/audio/transcriptions, /v1/audio/translations, /v1/models, /health)
python3 server_whisper.py --sph whisper_large_v3_cuckoo.sph --port 8000 --vad auto
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.mp3 -F model=whisper-large-v3-cuckoo -F response_format=verbose_json

# 5. Воспроизведение полных бенчмарков (Open ASR и FLEURS)
python3 eval.py --dataset librispeech --split test.other --sph whisper_large_v3_cuckoo.sph

# 6. Сборка нативного C++17 CPU (и CUDA при наличии nvcc)
cmake -S . -B /tmp/cuckoo_build -DCMAKE_BUILD_TYPE=Release && cmake --build /tmp/cuckoo_build --parallel
/tmp/cuckoo_build/cuckoo_whisper --self-test
/tmp/cuckoo_build/cuckoo_whisper -m whisper_large_v3_cuckoo.sph -w sample.wav -l auto -t 4
```

Флаг `--vad auto` отсекает длинную тишину и фоновый шум через Silero VAD (если установлен) либо встроенный спектральный детектор без внешних зависимостей, а `--no-pi0` включает расчёт полных 30 секунд на коротких клипах. HTTP-сервер работает со стандартным OpenAI Python SDK при указании адреса http://127.0.0.1:8000/v1.

## Содержимое репозитория

- `article/`: основная статья релиза ([RU](article/ARTICLE_RU.md), [EN](article/ARTICLE_EN.md)).
- `run_whisper.py`, `server_whisper.py`, `eval.py` и requirements-файлы: CLI, Python API, OpenAI-совместимый HTTP-сервер и скрипт оценки.
- `engine/`: движки Metal/MLX (`metal_mlx/`), нативный CUDA C++17 (`cuda_cpp/`), CUDA/Triton (`cuda_triton/`), чистый C++17 CPU (`cpu_cpp/`) и модуль VAD (`vad.py`) со сборкой `CMakeLists.txt`.
- `converter/`: скрипт сборки контейнера ([`convert_whisper_large_v3_to_sph.py`](converter/convert_whisper_large_v3_to_sph.py)).
- `tests/`: автономные модульные и математические тесты (`python3 -m unittest discover -s tests -v`).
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

Код движков, формат `.sph` и сжатые веса распространяются по лицензии **Cuckoo Non-Commercial Research License v1.0** ([LICENSE](LICENSE)) исключительно для некоммерческих исследований и личной оценки. **No patent license is granted for commercial use.** Приоритет защищён патентными заявками РФ (ФИПС) № 2026137954, № 2026137952, № 2026138012, № 2026138010 и № 2026138007. Уведомление об исходной базовой модели openai/whisper-large-v3 (Apache-2.0) сохранено в [DATASETS_AND_LICENSES.md](DATASETS_AND_LICENSES.md).
