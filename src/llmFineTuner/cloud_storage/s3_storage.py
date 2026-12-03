import os
from pathlib import Path
from typing import Optional

import boto3
from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

from llmFineTuner import logger
from llmFineTuner.constants import AWS_DEFAULT_REGION


class S3Storage:
    def __init__(self, bucket_name: str, region_name: Optional[str] = None):
        self.bucket_name = bucket_name
        self.client = boto3.client("s3", region_name=region_name or AWS_DEFAULT_REGION)

    def is_available(self) -> bool:
        try:
            self.client.head_bucket(Bucket=self.bucket_name)
            return True
        except (ClientError, BotoCoreError, NoCredentialsError) as e:
            logger.warning(f"S3 bucket {self.bucket_name} is not reachable: {e}")
            return False

    def list_keys(self, prefix: str) -> list[str]:
        prefix = prefix.rstrip("/") + "/"
        keys = []
        paginator = self.client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket_name, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys

    def prefix_exists(self, prefix: str) -> bool:
        try:
            return len(self.list_keys(prefix)) > 0
        except (ClientError, BotoCoreError, NoCredentialsError) as e:
            logger.warning(f"Unable to list s3://{self.bucket_name}/{prefix}: {e}")
            return False

    def upload_directory(self, local_dir: Path, prefix: str) -> list[str]:
        local_dir = Path(local_dir)
        prefix = prefix.rstrip("/")
        stale_keys = set(self.list_keys(prefix))
        uploaded = []
        for file_path in sorted(p for p in local_dir.rglob("*") if p.is_file()):
            key = f"{prefix}/{file_path.relative_to(local_dir).as_posix()}"
            self.client.upload_file(str(file_path), self.bucket_name, key)
            uploaded.append(key)
            stale_keys.discard(key)
        for key in stale_keys:
            self.client.delete_object(Bucket=self.bucket_name, Key=key)
        logger.info(f"Uploaded {len(uploaded)} files from {local_dir} to s3://{self.bucket_name}/{prefix}")
        return uploaded

    def download_directory(self, prefix: str, local_dir: Path) -> list[Path]:
        local_dir = Path(local_dir)
        prefix = prefix.rstrip("/")
        downloaded = []
        for key in self.list_keys(prefix):
            target = local_dir / key[len(prefix) + 1:]
            os.makedirs(target.parent, exist_ok=True)
            self.client.download_file(self.bucket_name, key, str(target))
            downloaded.append(target)
        logger.info(f"Downloaded {len(downloaded)} files from s3://{self.bucket_name}/{prefix} to {local_dir}")
        return downloaded
