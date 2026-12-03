# Deploying the fine-tuned model (QLoRA) to AWS – step-by-step guide

This guide takes you from an empty AWS account to a running application at
`http://<server-IP>:8080` that answers ML/DL questions using **your fine-tuned LoRA adapter**.
It describes what to click in the AWS console and on GitHub, and what to type in the terminal.

---

## Table of contents

0. [How it works (architecture)](#0-how-it-works-architecture)
1. [What you need before you start](#1-what-you-need-before-you-start)
2. [Cheat sheet: values you will write down](#2-cheat-sheet-values-you-will-write-down)
3. [Account security and cost limit (Budget)](#3-account-security-and-cost-limit-budget)
4. [Choosing an AWS region](#4-choosing-an-aws-region)
5. [S3 bucket for the model adapter](#5-s3-bucket-for-the-model-adapter)
6. [Uploading the fine-tuned adapter to S3](#6-uploading-the-fine-tuned-adapter-to-s3)
7. [ECR repository for the Docker image](#7-ecr-repository-for-the-docker-image)
8. [IAM user and access keys](#8-iam-user-and-access-keys)
9. [EC2 server](#9-ec2-server)
10. [Connecting to EC2 and installing Docker and AWS CLI](#10-connecting-to-ec2-and-installing-docker-and-aws-cli)
11. [EC2 as a GitHub self-hosted runner](#11-ec2-as-a-github-self-hosted-runner)
12. [GitHub secrets](#12-github-secrets)
13. [Running the deployment (GitHub Actions)](#13-running-the-deployment-github-actions)
14. [Verifying the fine-tuned model is running](#14-verifying-the-fine-tuned-model-is-running)
15. [Updating the model (new adapter)](#15-updating-the-model-new-adapter)
16. [Costs, stopping and restarting the server](#16-costs-stopping-and-restarting-the-server)
17. [Troubleshooting](#17-troubleshooting)
18. [Cleanup – deleting everything from AWS](#18-cleanup--deleting-everything-from-aws)
19. [Appendix A: manual deployment without GitHub Actions](#appendix-a-manual-deployment-without-github-actions)

---

## 0. How it works (architecture)

```
 Google Colab / local                         AWS
 ───────────────────────          ─────────────────────────────────────────────
  QLoRA training ──adapter──►  S3: s3://<bucket>/qa-assistant/adapter/  (~45 MB)
                                              │
 GitHub (push to main)                        │ adapter downloaded at startup
   │                                          ▼
   ├─ job 1: lint + tests (GitHub server)    EC2 (Ubuntu, Docker, self-hosted runner)
   ├─ job 2: docker build ──push──► ECR ──pull──► container "llm-qa-assistant" :8080
   └─ job 3: deploy (runs ON EC2)                 ├─ Qwen2.5-0.5B-Instruct (baked into the image)
                                                   └─ + LoRA adapter from S3 (merged at startup)
```

Key facts about this project:

| Element | Where it lives / where it comes from |
| --- | --- |
| Base model `Qwen/Qwen2.5-0.5B-Instruct` | downloaded from Hugging Face **while the Docker image is built** (`download_base_model.py`) |
| Fine-tuned LoRA adapter (`model/adapter/`) | **NOT in Git** (it is in `.gitignore`) and not in the image. The application downloads it **from S3** at startup |
| Adapter path in S3 | `qa-assistant/adapter/` (set in `config/config.yaml` → `model_pusher.s3_model_prefix`) |
| Docker image | built by GitHub Actions and pushed to **Amazon ECR** |
| Server | **EC2** with a GitHub runner installed, which pulls the image from ECR and starts the container |
| Application port | `8080` (HTML interface + FastAPI API) |
| Inference | on **CPU** (the image contains the CPU build of PyTorch), about 3 s per answer |

> **Key point:** if the adapter is not in S3, the application will still start, but it will serve the **base model
> without fine-tuning**. That is why step 6 is mandatory.

---

## 1. What you need before you start

- [ ] An **AWS account** with a payment card attached (https://aws.amazon.com → *Create an AWS Account*).
- [ ] A **GitHub account** and this repository pushed to GitHub (branch `main`).
- [ ] The **fine-tuned adapter** in the `model/adapter/` folder on your computer. The folder must contain at least:
  ```
  model/adapter/
  ├── adapter_config.json
  ├── adapter_model.safetensors   (~35 MB)
  ├── tokenizer.json
  ├── tokenizer_config.json
  ├── chat_template.jinja
  └── model_card.json
  ```
  Check that this is the adapter from the **full training run in Colab**, not a test one from a quick run:
  ```bash
  cat model/adapter/model_card.json
  ```
  Look at `published_at` and `metrics.rougeL`. The fine-tuned model should have a higher `rougeL` than `base_metrics.rougeL`.
  If you trained in Colab without S3 secrets, extract `qa_assistant_adapter.zip` into the project root.
- [ ] A **terminal** (macOS: Terminal/iTerm, Windows: PowerShell; `ssh` and `scp` are built into both).
- [ ] About **60–90 minutes** for the first deployment.

> **Costs:** the `t3.large` server is **not in the Free Tier**. Running non-stop it costs roughly 65–75 USD per month
> (details in [section 16](#16-costs-stopping-and-restarting-the-server)). Stop the instance when you are not using it.

---

## 2. Cheat sheet: values you will write down

Copy this table into a notepad and fill it in as you go. Values in `<BRACKETS>` throughout the guide refer to these fields.

| Name | Example | Your value |
| --- | --- | --- |
| `<REGION>` | `eu-central-1` | |
| `<BUCKET>` | `qa-assistant-models-jk7421` | |
| `<ECR_REPO>` | `llm-qa-assistant` | |
| `<ACCOUNT_ID>` | `123456789012` | |
| `<ACCESS_KEY_ID>` | `AKIA...` | |
| `<SECRET_ACCESS_KEY>` | `wJalr...` (secret!) | |
| `<EC2_IP>` | `3.120.45.67` | |
| `<KEY_FILE>` | `~/.ssh/llm-qa-assistant-key.pem` | |
| `<GITHUB_USER>/<REPO>` | `jan-kowalski/YouTube-Fine-Tuning` | |

> **Never** commit AWS keys to the repository or show them on a recording. The `.env` file is in `.gitignore`.

---

## 3. Account security and cost limit (Budget)

### 3.1. MFA on the root account (recommended)

1. Sign in at https://console.aws.amazon.com as **Root user** (email + password).
2. Click your account name in the **top right corner** → **Security credentials**.
3. In the **Multi-factor authentication (MFA)** section, click **Assign MFA device**.
4. **Device name:** `root-mfa` → select **Authenticator app** → **Next**.
5. Scan the QR code with an app (Google Authenticator, Authy, 1Password…), enter **two consecutive codes** → **Add MFA**.

### 3.2. Budget with an email alert (recommended)

1. In the console's top search bar, type **`Budgets`** and select **Billing and Cost Management → Budgets**.
2. Click **Create budget**.
3. **Budget setup:** keep **Use a template (simplified)**.
4. **Templates:** select **Monthly cost budget**.
5. **Budget name:** `llm-qa-assistant-budget`.
6. **Enter your budgeted amount ($):** e.g. `30` (you will get a warning when you exceed 85% and 100% of the amount).
7. **Email recipients:** enter your email address.
8. Click **Create budget**.

---

## 4. Choosing an AWS region

All resources (S3, ECR, EC2) must be in **the same region**. The examples use
**Europe (Frankfurt) `eu-central-1`**, the closest to Central Europe. You can choose `us-east-1` or another region,
but then use it everywhere.

1. In the AWS console, click the region name in the **top right corner** (next to the account name).
2. Select **Europe (Frankfurt) eu-central-1**.
3. Write down `<REGION>` = `eu-central-1`.

> Before each subsequent step, check that the top right corner still shows **Frankfurt**. The most common mistake
> is creating EC2 in a different region than ECR and S3.

---

## 5. S3 bucket for the model adapter

1. In the console search bar, type **`S3`** → click **S3**.
2. Click the orange **Create bucket** button.
3. Fill in the form:

   | Field | Value |
   | --- | --- |
   | **AWS Region** | `Europe (Frankfurt) eu-central-1` (if the field is shown) |
   | **Bucket type** | `General purpose` |
   | **Bucket name** | `qa-assistant-models-<random-suffix>`, e.g. `qa-assistant-models-jk7421` |
   | **Object Ownership** | `ACLs disabled (recommended)` |
   | **Block Public Access settings** | ✅ **Block all public access** (keep it checked!) |
   | **Bucket Versioning** | `Enable` (lets you roll back to a previous adapter) |
   | **Default encryption** | `Server-side encryption with Amazon S3 managed keys (SSE-S3)` |

   The bucket name must be **globally unique** and contain only lowercase letters, digits and hyphens.
4. At the bottom, click **Create bucket**.
5. Write down the name as `<BUCKET>`.

---

## 6. Uploading the fine-tuned adapter to S3

The application looks for the adapter at exactly this path:

```
s3://<BUCKET>/qa-assistant/adapter/adapter_config.json
s3://<BUCKET>/qa-assistant/adapter/adapter_model.safetensors
s3://<BUCKET>/qa-assistant/adapter/...
```

Do not rename `qa-assistant` or `adapter`, because the code reads them from `config/config.yaml`.

### Option A: via the console (clicking)

1. **S3** → click the name of your bucket `<BUCKET>`.
2. Click **Create folder** → **Folder name:** `qa-assistant` → **Create folder**.
3. Click the **`qa-assistant/`** folder to open it. The path at the top should read `<BUCKET> > qa-assistant/`.
4. Click **Upload**.
5. Click **Add folder** and in the file picker select the **`model/adapter`** folder from the project
   (select the `adapter` folder itself, not its contents) → **Upload**.
   The browser may ask "Upload N files?", so confirm.
6. The file list should show paths starting with `adapter/` (e.g. `adapter/adapter_config.json`).
7. Scroll down and click **Upload**. Wait for the **Upload succeeded** message → **Close**.
8. Check: open `qa-assistant/` → `adapter/`. There should be **6–7 files**, including
   `adapter_model.safetensors` (~35 MB) and `adapter_config.json`.

### Option B: via the AWS CLI (faster for later updates)

Requires the keys from [step 8](#8-iam-user-and-access-keys), so you can come back here later.

```bash
# macOS (Homebrew); on Windows download the MSI installer from https://aws.amazon.com/cli/
brew install awscli

aws configure
# AWS Access Key ID:     <ACCESS_KEY_ID>
# AWS Secret Access Key: <SECRET_ACCESS_KEY>
# Default region name:   eu-central-1
# Default output format: json

# from the project root:
aws s3 sync model/adapter s3://<BUCKET>/qa-assistant/adapter --delete --exclude ".DS_Store"

# verification:
aws s3 ls s3://<BUCKET>/qa-assistant/adapter/
```

### Option C: automatically from the Colab notebook

In the notebook `research/3_Google_Colab_QLoRA_Fine_Tuning.ipynb`, add the following secrets in Colab
(🔑 **Secrets** icon on the left): `MODEL_BUCKET_NAME`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
`AWS_DEFAULT_REGION`. The *Model Pusher* stage will upload the accepted adapter to `s3://<BUCKET>/qa-assistant/adapter`.

---

## 7. ECR repository for the Docker image

1. In the console search bar, type **`ECR`** → click **Elastic Container Registry**.
2. Make sure the region is **Frankfurt**.
3. In the left menu, select **Private registry → Repositories** → click **Create repository**.
4. Fill in the form:

   | Field | Value |
   | --- | --- |
   | **Visibility settings** (if shown) | `Private` |
   | **Repository name** | `llm-qa-assistant` (the account ID prefix is added automatically) |
   | **Image tag mutability** | **`Mutable`** ← important! The workflow overwrites the `latest` tag on every deployment |
   | **Encryption configuration** | `AES-256` |
   | **Image scan settings / Scan on push** | optionally enable |

5. Click **Create** / **Create repository**.
6. The repository list shows a **URI**, e.g.
   `123456789012.dkr.ecr.eu-central-1.amazonaws.com/llm-qa-assistant`.
   - `<ECR_REPO>` = `llm-qa-assistant` (**name only**, without the address, because that is what the workflow expects),
   - `<ACCOUNT_ID>` = the 12 digits at the start of the URI.

### 7.1. Automatic deletion of old images (recommended)

Every deployment adds an image several GB in size, and ECR charges for storage.

1. Click the repository name `llm-qa-assistant`.
2. In the left menu (or in the **Actions** menu), select **Lifecycle Policy** → **Create rule**.
3. Set:
   - **Rule priority:** `1`
   - **Rule description:** `keep last 3 images`
   - **Image status:** `Any`
   - **Match criteria:** `Image count more than` → `3`
4. Click **Save**.

---

## 8. IAM user and access keys

GitHub Actions and the container on EC2 need keys to push images to ECR and read the adapter from S3.
You will create a separate user with limited permissions. **Do not use root account keys.**

### 8.1. Creating the user

1. In the console search bar, type **`IAM`** → click **IAM**.
2. Left menu: **Access management → Users** → **Create user**.
3. **User name:** `github-actions-llm-qa-assistant`.
4. Do **NOT** check *Provide user access to the AWS Management Console* → **Next**.
5. **Permissions options:** select **Attach policies directly**.
6. In the policy search field, type `AmazonEC2ContainerRegistryFullAccess` and check the box next to that policy.
7. Click **Next** → **Create user**.

### 8.2. Access to your S3 bucket only (inline policy)

1. Click the name of the new user `github-actions-llm-qa-assistant`.
2. **Permissions** tab → **Add permissions** → **Create inline policy**.
3. Switch the editor from **Visual** to **JSON**.
4. Delete all the content and paste the JSON below, replacing **both** occurrences of `<BUCKET>` with your bucket name:

   ```json
   {
     "Version": "2012-10-17",
     "Statement": [
       {
         "Sid": "ListModelBucket",
         "Effect": "Allow",
         "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
         "Resource": "arn:aws:s3:::<BUCKET>"
       },
       {
         "Sid": "ReadWriteAdapterObjects",
         "Effect": "Allow",
         "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject"],
         "Resource": "arn:aws:s3:::<BUCKET>/*"
       }
     ]
   }
   ```

5. **Next** → **Policy name:** `llm-qa-assistant-s3-model-bucket` → **Create policy**.

> A simpler but less secure alternative: in step 8.1 also attach `AmazonS3FullAccess`, which grants access to
> **all** buckets in the account.

### 8.3. Access keys

1. On the same user, open the **Security credentials** tab.
2. **Access keys** section → **Create access key**.
3. **Use case:** select **Application running outside AWS** (or **Other**) → **Next**.
4. **Description tag value:** `github-actions` → **Create access key**.
5. **Now or never:** click **Download .csv file** and/or copy:
   - **Access key** → `<ACCESS_KEY_ID>`
   - **Secret access key** (click **Show**) → `<SECRET_ACCESS_KEY>`

   The secret cannot be displayed again later. If you lose it, create a new key.
6. Click **Done**.

---

## 9. EC2 server

### 9.1. Launching the instance

1. In the console search bar, type **`EC2`** → click **EC2**. Check that the region is **Frankfurt**.
2. Click **Launch instance** (orange button).
3. **Name and tags → Name:** `llm-qa-assistant`.
4. **Application and OS Images (AMI):**
   - click the **Ubuntu** tile,
   - from the list select **Ubuntu Server 24.04 LTS (HVM), SSD Volume Type**,
   - **Architecture:** **64-bit (x86)** ← important! The Docker image and the setup script target x86_64.
     Do **not** choose *64-bit (Arm)* or `t4g` instances.
5. **Instance type:** `t3.large` (2 vCPU, 8 GiB RAM).
   - Less than 8 GiB RAM (e.g. `t3.medium`) risks running out of memory while loading the model and merging the adapter.
   - Faster answers: `t3.xlarge` (4 vCPU, 16 GiB), but twice the price.
6. **Key pair (login):** click **Create new key pair**:
   - **Key pair name:** `llm-qa-assistant-key`
   - **Key pair type:** `RSA`
   - **Private key file format:** `.pem`
   - **Create key pair**. The file `llm-qa-assistant-key.pem` downloads automatically. Don't lose it!
7. **Network settings** → click **Edit**:
   - **VPC:** default
   - **Subnet:** `No preference`
   - **Auto-assign public IP:** **Enable**
   - **Firewall (security groups):** **Create security group**
   - **Security group name:** `llm-qa-assistant-sg`
   - **Description:** `SSH and FastAPI 8080`
   - **Inbound Security Group Rules:**
     - Rule 1 (already exists): **Type** `ssh`, **Port** `22`, **Source type** **`My IP`**
     - Click **Add security group rule**. Rule 2: **Type** `Custom TCP`, **Port range** `8080`,
       **Source type** → **`My IP`** (recommended) or **`Anywhere`** (`0.0.0.0/0`) if the application should be public
       (e.g. a demo for viewers).
8. **Configure storage:** change `8` to **`30`** GiB, type **gp3**.
   The Docker image (PyTorch + base model) takes several GB, and 8 GiB is not enough.
9. In the **Summary** panel on the right, check: `Ubuntu 24.04`, `t3.large`, `30 GiB` → click **Launch instance**.
10. Click **View all instances**. Wait until **Instance state** = `Running` and **Status check** = `3/3 checks passed`
    (1–3 minutes).
11. Select the instance and in the bottom panel (**Details**) copy the **Public IPv4 address** → `<EC2_IP>`.

> ⚠️ **Port 8080 security:** the application has no login. The `POST /train` endpoint (the "Train" button in the UI)
> starts training on the server, which on a CPU would take many hours and block the machine. If you open the port
> to **Anywhere**, keep in mind that anyone with the IP address can call it. On EC2 **do not click "Train"**: train in Colab.

> **Your IP changed** (different Wi-Fi network) and you can't connect? EC2 → **Security Groups** →
> `llm-qa-assistant-sg` → **Edit inbound rules** → set **Source: My IP** again on the rules → **Save rules**.

---

## 10. Connecting to EC2 and installing Docker and AWS CLI

### 10.1. Preparing the key (on your computer)

**macOS / Linux:**

```bash
mkdir -p ~/.ssh
mv ~/Downloads/llm-qa-assistant-key.pem ~/.ssh/
chmod 400 ~/.ssh/llm-qa-assistant-key.pem
```

**Windows (PowerShell):**

```powershell
Move-Item $HOME\Downloads\llm-qa-assistant-key.pem $HOME\.ssh\
icacls $HOME\.ssh\llm-qa-assistant-key.pem /inheritance:r /grant:r "$($env:USERNAME):(R)"
```

### 10.2. Copying the setup script to the server

In the terminal, **in the project root**:

```bash
scp -i ~/.ssh/llm-qa-assistant-key.pem scripts/ec2_setup.sh ubuntu@<EC2_IP>:~
```

On the first connection you will be asked `Are you sure you want to continue connecting (yes/no)?`, so type `yes`.

### 10.3. Logging in to the server

```bash
ssh -i ~/.ssh/llm-qa-assistant-key.pem ubuntu@<EC2_IP>
```

The prompt changes to `ubuntu@ip-172-31-...:~$`, which means you are on the server.

> Alternative without a terminal: EC2 → select the instance → **Connect** → **EC2 Instance Connect** tab →
> **Connect**. A terminal opens in the browser. In that case, create the file manually in step 10.4:
> `nano ec2_setup.sh`, paste the contents of `scripts/ec2_setup.sh`, save (`Ctrl+O`, `Enter`, `Ctrl+X`).

### 10.4. Running the script (on the server)

```bash
chmod +x ec2_setup.sh
./ec2_setup.sh
```

The script:
1. updates the system (`apt-get update/upgrade`),
2. installs **Docker** and adds the `ubuntu` user to the `docker` group,
3. installs **AWS CLI v2**.

This takes 3–6 minutes. If a purple/pink window *"Which services should be restarted?"* or
*"Pending kernel upgrade"* appears, press **Enter** (keep the defaults).

### 10.5. Logging in again and verifying

The `docker` group permissions only take effect after you log in again:

```bash
exit
```

```bash
ssh -i ~/.ssh/llm-qa-assistant-key.pem ubuntu@<EC2_IP>
```

Check:

```bash
docker run --rm hello-world     # should print "Hello from Docker!" (without sudo!)
aws --version                   # aws-cli/2.x.x ...
df -h /                         # Size about 29G
free -h                         # Mem: total about 7.6Gi
```

If the script updated the kernel, restart the server: `sudo reboot`, wait about a minute and log in again.

---

## 11. EC2 as a GitHub self-hosted runner

The last workflow job (`continuous-deployment`) has `runs-on: self-hosted`, which means it runs **on your EC2**.
That is why the server must be registered as a runner in the repository.

### 11.1. Securing the runner in a public repository (important!)

A self-hosted runner in a **public** repo can execute code from someone else's Pull Request. Block that:

1. GitHub → your repo → **Settings** → left menu **Actions → General**.
2. Section **Approval for running fork pull request workflows from contributors**
   (or *Fork pull request workflows from outside collaborators*) → select
   **Require approval for all external contributors** (the most restrictive option).
3. **Save**.

### 11.2. Registering the runner

1. GitHub → your repo → **Settings** → left menu **Actions → Runners**.
2. Click the green **New self-hosted runner** button.
3. **Runner image:** `Linux`, **Architecture:** `x64`.
4. The page shows two blocks of commands: **Download** and **Configure**. Copy them **from GitHub** (they contain the
   current runner version and a one-time token) and paste them **into the SSH terminal on EC2**.

   **Download** (example; the version and checksum will differ):
   ```bash
   mkdir actions-runner && cd actions-runner
   curl -o actions-runner-linux-x64-X.Y.Z.tar.gz -L https://github.com/actions/runner/releases/download/vX.Y.Z/actions-runner-linux-x64-X.Y.Z.tar.gz
   echo "<sha256>  actions-runner-linux-x64-X.Y.Z.tar.gz" | shasum -a 256 -c
   tar xzf ./actions-runner-linux-x64-X.Y.Z.tar.gz
   ```

   **Configure:**
   ```bash
   ./config.sh --url https://github.com/<GITHUB_USER>/<REPO> --token <TOKEN_FROM_GITHUB>
   ```
   Answers to the configuration prompts:

   | Prompt | What to enter |
   | --- | --- |
   | `Enter the name of the runner group to add this runner to` | **Enter** (Default) |
   | `Enter the name of runner` | `ec2-llm-qa-assistant` |
   | `Enter any additional labels` | **Enter** (labels stay `self-hosted, Linux, X64`) |
   | `Enter name of work folder` | **Enter** (`_work`) |

   The token is valid for **1 hour**. If it has expired, refresh the *New self-hosted runner* page and copy a new one.

5. Do **NOT** run `./run.sh` (it would only work until you close SSH). Install the runner as a system service that
   starts together with the server:

   ```bash
   sudo ./svc.sh install
   sudo ./svc.sh start
   sudo ./svc.sh status        # should show: active (running)
   ```

6. Go back to GitHub: **Settings → Actions → Runners**. The runner `ec2-llm-qa-assistant` should have a green
   **Idle** status.

---

## 12. GitHub secrets

1. GitHub → repo → **Settings** → left menu **Secrets and variables → Actions**.
2. **Secrets** tab → **New repository secret** button. Add **5 secrets** (each one separately: *Name*, *Secret*,
   **Add secret**):

   | Name (exactly like this) | Secret (value) |
   | --- | --- |
   | `AWS_ACCESS_KEY_ID` | `<ACCESS_KEY_ID>` |
   | `AWS_SECRET_ACCESS_KEY` | `<SECRET_ACCESS_KEY>` |
   | `AWS_DEFAULT_REGION` | `eu-central-1` (your `<REGION>`) |
   | `ECR_REPO` | `llm-qa-assistant` (**name only**, without `123456789012.dkr.ecr...`) |
   | `MODEL_BUCKET_NAME` | `<BUCKET>` (**name only**, without `s3://`) |

3. Check that the *Repository secrets* list has 5 entries, with no typos and no trailing spaces.

---

## 13. Running the deployment (GitHub Actions)

The workflow `.github/workflows/main.yaml` runs automatically after every `push` to `main` (except for changes only in
`README.md` and `research/**`). You can also run it manually.

### Option A: manually from GitHub

1. GitHub → repo → **Actions** tab.
2. On the left, click the **CI/CD - QLoRA ML & DL Q&A Assistant** workflow.
3. On the right, click **Run workflow** → **Branch: main** → green **Run workflow**.

### Option B: via push

```bash
git add .
git commit -m "Deploy to AWS"
git push origin main
```

### What happens (click the run to see details)

| Job | Where | What it does | Time (approximate) |
| --- | --- | --- | --- |
| **Continuous Integration** | GitHub server | installs dependencies, `ruff`, `dvc dag`, `pytest` | 5–10 min |
| **Build and push image to Amazon ECR** | GitHub server | `docker build` (downloads the base model), push to ECR | 10–20 min |
| **Deploy container to Amazon EC2** | **your EC2** | `docker pull`, `docker run`, waits for `/health` | 3–8 min |

All three jobs should finish with a green ✅. If job 3 hangs on *"Waiting for a runner to pick up this
job…"*, the runner on EC2 is offline (see [section 17](#17-troubleshooting)).

You can also watch the image in the console: **ECR → Repositories → llm-qa-assistant**. It should show the `latest`
tag and the commit SHA tag.

---

## 14. Verifying the fine-tuned model is running

### 14.1. In the browser

- Interface: **`http://<EC2_IP>:8080`**. Type a question, select a level (*Beginner…Expert*) and a style
  (*brief/concise*), then click the generate button.
- Model information: **`http://<EC2_IP>:8080/model`**. Look for:
  ```json
  {
    "loaded": true,
    "base_model": "Qwen/Qwen2.5-0.5B-Instruct",
    "fine_tuned": true,
    "adapter_source": "s3://<BUCKET>/qa-assistant/adapter",
    "device": "cpu",
    "model_card": { "metrics": { "rougeL": ... } }
  }
  ```
  - `"fine_tuned": true` and an `adapter_source` starting with `s3://` mean **your adapter from S3 is running** ✅
  - `"fine_tuned": false` means the base model is being served because the adapter was not found (see section 17).
  - `"loaded": false` right after startup is normal: the model loads in the background for 30–90 s. Refresh the page.

### 14.2. From the terminal (on your computer)

```bash
curl http://<EC2_IP>:8080/health

curl -X POST http://<EC2_IP>:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"question": "How does dropout prevent overfitting?", "level": "Beginner", "style": "concise"}'
```

### 14.3. Container logs (on EC2 via SSH)

```bash
docker ps                                  # container llm-qa-assistant, STATUS: Up ... (healthy)
docker logs --tail 50 llm-qa-assistant
```

Look for these lines in the logs:

```
Downloaded 7 files from s3://<BUCKET>/qa-assistant/adapter to model/adapter_download
Fine-tuned adapter loaded from s3://<BUCKET>/qa-assistant/adapter
```

---

## 15. Updating the model (new adapter)

A new adapter does **not** require rebuilding the image or re-running GitHub Actions:

1. Train a new adapter (Colab) and upload it to `s3://<BUCKET>/qa-assistant/adapter/`
   ([step 6](#6-uploading-the-fine-tuned-adapter-to-s3); with option A, first delete the old files from the `adapter/`
   folder, or upload the new ones to the same place, overwriting them).
2. Tell the application to reload the model:
   ```bash
   curl -X POST http://<EC2_IP>:8080/reload
   ```
   or restart the container on EC2: `docker restart llm-qa-assistant`.
3. Check `http://<EC2_IP>:8080/model`: `model_card.published_at` should show the new date.

**Rolling back to a previous version:** thanks to bucket versioning, open the file in S3 → **Versions** tab → select
an older version → **Download** and upload it again (or use **Restore** if available). Then call `/reload`.

**Changing application code** (e.g. `app.py`, `templates/index.html`, `params.yaml`) requires a commit and a push to
`main`. GitHub Actions will build and deploy the new image automatically.

---

## 16. Costs, stopping and restarting the server

### Approximate costs (Frankfurt region, on-demand prices; check current ones at https://calculator.aws)

| Resource | Cost |
| --- | --- |
| EC2 `t3.large` | about 0.10 USD/h, i.e. about 70 USD/month running 24/7 |
| EBS gp3 disk, 30 GiB | about 3 USD/month (you also pay while the instance is stopped) |
| Public IPv4 address | about 3.6 USD/month (only while the instance is running) |
| ECR | about 0.10 USD per GB/month (hence the lifecycle policy from step 7.1) |
| S3 (45 MB) | a few cents |
| GitHub Actions | free in a public repo; uses free minutes in a private repo |

### Stopping the server (when you are not using it)

EC2 → **Instances** → select `llm-qa-assistant` → **Instance state** → **Stop instance** → **Stop**.

### Starting it again

EC2 → **Instances** → select → **Instance state** → **Start instance**.

- **The public IP address will change.** Copy the new `Public IPv4 address`.
- Docker, the container (`--restart unless-stopped`) and the GitHub runner (`svc.sh` service) start automatically.
  After 1–2 minutes the application is available at the new address.
- Fixed address: EC2 → **Network & Security → Elastic IPs** → **Allocate Elastic IP address** → **Allocate** →
  select it → **Actions → Associate Elastic IP address** → choose the instance → **Associate**.
  (An Elastic IP is billed even while the instance is stopped.)

> While EC2 is stopped, the *Deploy* job in GitHub Actions waits for the runner and fails after 24 h.
> Start the instance, then in **Actions** click **Re-run failed jobs**.

---

## 17. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| **Deploy** job hangs on *Waiting for a runner* | runner offline / EC2 stopped | on EC2: `cd ~/actions-runner && sudo ./svc.sh status`; if it isn't running: `sudo ./svc.sh start` |
| `permission denied while trying to connect to the Docker daemon socket` | runner lacks the `docker` group | on EC2: `sudo usermod -aG docker ubuntu`, then `cd ~/actions-runner && sudo ./svc.sh stop && sudo ./svc.sh start` |
| Build: `name unknown: The repository with name ... does not exist` | wrong `ECR_REPO` secret or repo in another region | `ECR_REPO` = name only (`llm-qa-assistant`), `AWS_DEFAULT_REGION` = the ECR repo's region |
| Build: `tag invalid: The image tag 'latest' already exists ... immutable` | ECR has *Immutable* tags | ECR → repo → **Edit** → **Image tag mutability: Mutable** → **Save** |
| `The security token included in the request is invalid` / `InvalidClientTokenId` | wrong keys in the secrets | create a new access key (step 8.3) and replace both secrets |
| `/model` shows `"fine_tuned": false` | no adapter in S3 / wrong path / missing permissions | check that `s3://<BUCKET>/qa-assistant/adapter/adapter_config.json` exists; `MODEL_BUCKET_NAME` secret = name only; bucket region = `AWS_DEFAULT_REGION`; look for `S3 bucket ... is not reachable` in the logs |
| S3 contains `qa-assistant/adapter/adapter/...` or `adapter/...` without `qa-assistant` | folder uploaded at the wrong level | delete and upload again so the path is exactly `qa-assistant/adapter/<files>` |
| `AccessDenied` on `HeadBucket` / `ListObjectsV2` | inline policy with the wrong bucket name | IAM → user → Permissions → edit the policy, fix `<BUCKET>` (2 places) |
| Deploy job: *Wait for the health check* fails | the container crashed | on EC2: `docker logs --tail 200 llm-qa-assistant` |
| Container keeps restarting, `Killed` in the logs | out of RAM | use `t3.large` or larger; check `free -h` |
| `no space left on device` | disk too small | EC2 → Volumes → **Modify volume** → 30+ GiB, then on the server: `sudo growpart /dev/nvme0n1 1 && sudo resize2fs /dev/nvme0n1p1`; cleanup: `docker system prune -af` |
| Browser: *This site can't be reached* on `:8080` | port closed / IP changed | Security group → Inbound: `Custom TCP 8080` from your IP; check the current Public IPv4 |
| `ssh: connect to host ... Operation timed out` | your IP or the server's IP changed | fix the SSH rule (**My IP**) and use the current Public IPv4 |
| `WARNING: UNPROTECTED PRIVATE KEY FILE!` | wrong `.pem` permissions | `chmod 400 ~/.ssh/llm-qa-assistant-key.pem` |
| CI job (tests) red | error in code/tests | run `pytest -q` and `ruff check src app.py main.py tests --select E,F,W --ignore E501` locally |
| Very slow answers (>15 s) | the `t3` instance ran out of CPU credits | EC2 → instance → **Actions → Instance settings → Change credit specification → Unlimited**, or a larger instance |

Useful commands on EC2:

```bash
docker ps -a                                    # container status
docker logs -f llm-qa-assistant                 # live logs (Ctrl+C to exit)
docker restart llm-qa-assistant                 # restart the application
docker exec -it llm-qa-assistant ls model/adapter   # what is actually inside the container
journalctl -u 'actions.runner.*' -n 50          # GitHub runner logs
```

---

## 18. Cleanup – deleting everything from AWS

Do this when you no longer need the project, so you stop paying:

1. **EC2:** Instances → select → **Instance state → Terminate (delete) instance** → **Terminate**.
   The EBS disk is deleted together with the instance.
2. **Elastic IP** (if you allocated one): Elastic IPs → select → **Actions → Release Elastic IP addresses**.
3. **Security group:** Security Groups → `llm-qa-assistant-sg` → **Actions → Delete security groups**
   (after the instance is deleted).
4. **Key pair:** Key Pairs → `llm-qa-assistant-key` → **Actions → Delete**.
5. **ECR:** Repositories → select `llm-qa-assistant` → **Delete** → type `delete` → **Delete**.
6. **S3:** select the bucket → **Empty** → type `permanently delete` → **Empty**; then select the bucket →
   **Delete** → type the bucket name → **Delete bucket**.
7. **IAM:** Users → `github-actions-llm-qa-assistant` → **Delete** → confirm.
8. **GitHub:** Settings → Actions → Runners → runner → **Remove**; Settings → Secrets → delete the 5 secrets.

---

## Appendix A: manual deployment without GitHub Actions

A faster path, e.g. for testing, when you don't want to set up the runner, ECR or GitHub secrets.
You build the image directly on EC2. Complete steps **3–6** (S3 + adapter), **8** (IAM, if the adapter should come from
S3), **9–10** (EC2 with Docker), and then on EC2:

```bash
# 1. Get the code (for a private repo use a token, or copy the project via scp)
git clone https://github.com/<GITHUB_USER>/<REPO>.git
cd <REPO>

# 2. Build the image (10–20 min on t3.large)
docker build -t llm-qa-assistant .

# 3a. Run with the adapter from S3
docker run -d --name llm-qa-assistant --restart unless-stopped \
  -e AWS_ACCESS_KEY_ID="<ACCESS_KEY_ID>" \
  -e AWS_SECRET_ACCESS_KEY="<SECRET_ACCESS_KEY>" \
  -e AWS_DEFAULT_REGION="eu-central-1" \
  -e MODEL_BUCKET_NAME="<BUCKET>" \
  -p 8080:8080 llm-qa-assistant
```

**3b. Or without S3: with the adapter copied from your computer.** On your computer, in the project folder:

```bash
scp -i ~/.ssh/llm-qa-assistant-key.pem -r model/adapter ubuntu@<EC2_IP>:~/<REPO>/model/
```

Then on EC2:

```bash
cd ~/<REPO>
docker run -d --name llm-qa-assistant --restart unless-stopped \
  -v "$PWD/model:/app/model" \
  -p 8080:8080 llm-qa-assistant
```

Verification is the same as in [section 14](#14-verifying-the-fine-tuned-model-is-running). In variant 3b,
`adapter_source` will point to `model/adapter` rather than `s3://...`.

---

### Path summary (checklist)

- [ ] Budget + MFA
- [ ] Region `eu-central-1` everywhere
- [ ] S3 bucket → adapter in `qa-assistant/adapter/`
- [ ] ECR repository `llm-qa-assistant` (**Mutable**)
- [ ] IAM user + S3 inline policy + access key
- [ ] EC2 `t3.large`, Ubuntu 24.04 **x86**, 30 GiB, ports 22 and 8080
- [ ] `ec2_setup.sh` + log in again
- [ ] GitHub runner as a service (`svc.sh`), status **Idle**
- [ ] 5 secrets in GitHub
- [ ] Workflow green ✅
- [ ] `http://<EC2_IP>:8080/model` → `"fine_tuned": true`, `adapter_source: s3://...`
