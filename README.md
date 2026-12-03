# ML & DL Q&A Assistant - QLoRA Fine-Tuning MLOps Project

End to end MLOps project that fine-tunes a small instruction language model with **QLoRA** to answer machine learning,
deep learning, reinforcement learning, TensorFlow and PyTorch questions like a tutor. The user controls the
**audience level** (Beginner, Intermediate, Skilled, Advanced, Expert) and the **answer style** (brief or concise).

- Dataset: [Koushim/qa-ml-dl-jsonl](https://huggingface.co/datasets/Koushim/qa-ml-dl-jsonl) (MIT)
- Base model: [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- Fine-tuning: QLoRA (4-bit NF4 + double quantization, LoRA r=16 on all linear layers) with PEFT and Transformers
- Pipeline orchestration: DVC
- Model registry: Amazon S3 (only the ~45 MB LoRA adapter is versioned, the base model comes from the Hugging Face Hub)
- Serving: FastAPI + HTML test interface
- CI/CD: GitHub Actions -> Amazon ECR -> Amazon EC2 (self-hosted runner)
- GPU training in the cloud: Google Colab notebook

## Project structure

```
src/llmFineTuner/
    cloud_storage/s3_storage.py         S3 helper: upload, download and list adapter files
    components/data_ingestion.py        downloads the brief and concise answer files, grouped train/test split
    components/data_validation.py       schema, missing values, unknown labels, leakage and drift report
    components/data_transformation.py   cleaning, label normalization, deduplication, token length filtering
    components/model_trainer.py         QLoRA / LoRA fine-tuning with the Hugging Face Trainer
    components/model_evaluation.py      perplexity, ROUGE, token F1 of base, fine-tuned and production models
    components/model_pusher.py          publishes the accepted adapter to model/adapter and S3
    config/configuration.py             ConfigurationManager building typed configs from the YAML files
    constants/                          paths and environment based settings
    entity/config_entity.py             frozen dataclasses for every stage
    pipeline/stage_0X_*.py              one entry point per DVC stage
    pipeline/prediction.py              PredictionPipeline used by the API (S3 -> local adapter -> base model)
    pipeline/download_base_model.py     caches the base model (used during the Docker build)
    utils/                              IO helpers, prompts, tokenization with prompt masking, generation, metrics
config/config.yaml                      artifact paths and dataset files
config/schema.yaml                      data contract (columns, levels, styles, thresholds)
params.yaml                             model, LoRA, training, evaluation and generation hyperparameters
dvc.yaml                                six stage DVC pipeline
main.py                                 runs all stages without DVC
app.py                                  FastAPI application
templates/index.html                    HTML test interface
research/1_EDA_ML_DL_QA_Dataset.ipynb                 exploratory data analysis
research/2_Preprocessing_and_QLoRA_Fine_Tuning.ipynb  research version of preprocessing and QLoRA training
research/3_Google_Colab_QLoRA_Fine_Tuning.ipynb       full pipeline on a Colab GPU
tests/                                  unit and API tests
Dockerfile, docker-compose.yml          CPU inference image with the base model baked in
.github/workflows/main.yaml             CI/CD
scripts/ec2_setup.sh                    EC2 bootstrap (Docker, AWS CLI, runner instructions)
```

## Data

| File | Rows | Used |
| --- | --- | --- |
| `brief_questions_with_answers.jsonl` | 24,215 | yes, style `brief` (~40 words) |
| `concise_questions_with_answers.jsonl` | 21,183 | yes, style `concise` (~20 words) |
| `questions.jsonl` | 24,510 | no, questions without answers |

Data preparation decisions:

* Numeric and list answers (e.g. `0.686`, `[0.659, 0.242, 0.099]`) are converted to text.
* Most questions exist in both styles, so the train/test split is **grouped by normalized question** (no leakage).
* Noisy levels (`expert`, `exploration policies`, empty) are normalized or replaced with `Intermediate`.
* Answers shorter than 20 characters and repeated `(question, style)` pairs are removed.
* Result: ~36.5k training and ~4.1k test examples, ~105 tokens per example.

## Prompt

```
system:    You are an expert machine learning and deep learning tutor. Answer the question accurately and clearly.
           Tailor the explanation to a {level} audience. {Answer in two or three sentences. | Answer in one short sentence.}
user:      {question}
assistant: {answer}        <- the only tokens contributing to the loss
```

## Fine-tuning method

QLoRA was chosen because it trains on consumer GPUs (T4, GTX/RTX with 6 GB+) without hurting quality:

* the frozen base model is loaded in 4-bit NF4 with double quantization, compute dtype float16
* LoRA adapters (r=16, alpha=32, dropout=0.05) on `q,k,v,o,gate,up,down` projections, ~8.8M trainable parameters (1.75%)
* paged 8-bit AdamW, cosine schedule, gradient checkpointing, length grouped batches
* without CUDA / bitsandbytes the trainer automatically falls back to regular LoRA (`FINE_TUNING.METHOD` in `params.yaml`)

The evaluation stage scores the base model, the new adapter and the current production adapter on the same test sample.
The new adapter is accepted only when its ROUGE-L beats the reference by more than `EVALUATION.CHANGE_THRESHOLD`.
The served model merges the adapter into the float16 (GPU) or float32 (CPU) base model.

## How to run locally (Windows, uv, everything on drive D:)

```powershell
$env:UV_CACHE_DIR = "D:/uv/cache"
$env:UV_PYTHON_INSTALL_DIR = "D:/uv/python"
D:/uv/bin/bin/uv.exe venv .venv --python 3.11
D:/uv/bin/bin/uv.exe pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cu128
D:/uv/bin/bin/uv.exe pip install --python .venv/Scripts/python.exe -r requirements-dev.txt
.venv\Scripts\activate
Copy-Item .env.example .env
```

`.env` keeps the Hugging Face cache on drive D: (`HF_HOME=D:/hf_cache`) and holds the optional AWS settings.
On Linux / macOS use `pip install -r requirements-dev.txt` in any Python 3.10+ environment.

Train (all six stages):

```bash
python main.py
```

or with DVC (only changed stages are re-executed):

```bash
dvc repro
dvc metrics show
dvc dag
```

Run a single stage:

```bash
python src/llmFineTuner/pipeline/stage_04_model_trainer.py
```

Use a modified copy of `params.yaml` (e.g. a quick run with `TRAINING.MAX_TRAIN_SAMPLES: 512`) without editing the original:

```powershell
Copy-Item params.yaml params_custom.yaml
$env:PARAMS_FILE = "params_custom.yaml"; python main.py
```

Serve the model and open http://localhost:8080:

```bash
python app.py
```

Tests:

```bash
pytest -q
ruff check src app.py main.py tests --select E,F,W --ignore E501
```

> A full epoch needs a modern GPU. On a GTX 1660 Ti the throughput is ~2 examples/s (several hours per epoch),
> on a Colab T4 the full run takes roughly 30-60 minutes. Use the Colab notebook for the full training.

## Training on Google Colab

1. Push the repository to GitHub.
2. Open `research/3_Google_Colab_QLoRA_Fine_Tuning.ipynb` in Colab, select a **T4 GPU** runtime.
3. Set `REPO_URL` (or `PROJECT_SOURCE = "upload"` and upload a zip of the project).
4. Optional Colab secrets: `GITHUB_TOKEN`, `HF_TOKEN`, `MODEL_BUCKET_NAME`, `AWS_ACCESS_KEY_ID`,
   `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`.
5. Run all cells. With S3 secrets the accepted adapter is uploaded to `s3://<bucket>/qa-assistant/adapter` and the
   deployed container picks it up on its next start (or via `POST /reload`). Without them, download
   `qa_assistant_adapter.zip` and extract it into the project root (`model/adapter/...`).

## API

| Method | Path | Description |
| --- | --- | --- |
| GET | `/` | HTML test interface |
| GET | `/health` | liveness + model loaded flag |
| GET | `/model` | base model, adapter source, device, evaluation metrics |
| POST | `/predict` | `{"question": "...", "level": "Beginner", "style": "concise", "temperature": 0.2, "max_new_tokens": 256}` |
| POST | `/train` | starts the training pipeline in the background |
| GET | `/train/status` | status and last log lines of the training job |
| POST | `/reload` | reloads the adapter (e.g. after a new upload to S3) |

```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
     -d '{"question": "How does dropout prevent overfitting?", "level": "Beginner", "style": "concise"}'
```

## Docker

```bash
docker build -t llm-qa-assistant .
docker run -p 8080:8080 -v ${PWD}/model:/app/model llm-qa-assistant
```

or `docker compose up --build`. The image contains the CPU build of PyTorch and the cached base model. The adapter is
taken from S3 (`MODEL_BUCKET_NAME` + AWS credentials) or from the mounted `model/adapter` directory.

## AWS deployment (GitHub Actions)

1. **IAM user** with `AmazonEC2ContainerRegistryFullAccess` and `AmazonS3FullAccess` (or a policy limited to the bucket).
2. **S3 bucket** for the adapter, e.g. `qa-assistant-models-<suffix>`.
3. **ECR repository**, e.g. `llm-qa-assistant`.
4. **EC2 instance**: Ubuntu, at least `t3.large` (8 GB RAM), 30 GB disk, inbound TCP 8080.
5. On the instance run `scripts/ec2_setup.sh` and register it as a GitHub **self-hosted runner**
   (repository -> Settings -> Actions -> Runners).
6. Repository secrets (Settings -> Secrets and variables -> Actions):

| Secret | Example |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | IAM access key |
| `AWS_SECRET_ACCESS_KEY` | IAM secret key |
| `AWS_DEFAULT_REGION` | `us-east-1` |
| `ECR_REPO` | `llm-qa-assistant` |
| `MODEL_BUCKET_NAME` | `qa-assistant-models-<suffix>` |

The workflow runs lint, the DVC DAG check and the tests, builds and pushes the image to ECR and starts the container on
the EC2 runner. The application is available at `http://<ec2-public-ip>:8080`.

## Workflow for changes

1. Update `config/config.yaml`, `config/schema.yaml`, `params.yaml`
2. Update the entities in `src/llmFineTuner/entity`
3. Update the `ConfigurationManager`
4. Update the components
5. Update the pipeline stages and `main.py`
6. Update `dvc.yaml`
7. Update `app.py` and `templates/index.html`