"""
IBM Cloud Object Storage (COS) client setup -- reconstructed from the
original project report's code cells. Requires an IBM Cloud account and
COS instance; nothing here works without real credentials supplied via
environment variables (never hardcode an API key in this file or commit
one to git).

Required environment variables:
    IBM_COS_API_KEY        -- COS instance API key
    IBM_COS_BUCKET         -- target bucket name
    IBM_COS_ENDPOINT_URL   -- e.g. https://s3.us-south.cloud-object-storage.appdomain.cloud
    IBM_COS_AUTH_ENDPOINT  -- defaults to https://iam.cloud.ibm.com/oidc/token if unset
"""
import os

import ibm_boto3
import pandas as pd

DEFAULT_AUTH_ENDPOINT = "https://iam.cloud.ibm.com/oidc/token"


class MissingCredentialsError(RuntimeError):
    """Raised when a required IBM Cloud environment variable isn't set --
    fails loudly rather than silently falling back to something else, since
    there's no safe default for cloud credentials."""


def get_cos_client():
    api_key = os.environ.get("IBM_COS_API_KEY")
    endpoint_url = os.environ.get("IBM_COS_ENDPOINT_URL")
    if not api_key or not endpoint_url:
        raise MissingCredentialsError(
            "IBM_COS_API_KEY and IBM_COS_ENDPOINT_URL must both be set to use the "
            "IBM Watson path. For a no-credentials-needed demo, use the local "
            "baseline classifier instead (see src/baseline_classifier.py / main.py)."
        )

    return ibm_boto3.client(
        service_name="s3",
        ibm_api_key_id=api_key,
        ibm_auth_endpoint=os.environ.get("IBM_COS_AUTH_ENDPOINT", DEFAULT_AUTH_ENDPOINT),
        endpoint_url=endpoint_url,
    )


def load_dataset_from_cos(object_key: str) -> pd.DataFrame:
    """Loads a CSV object out of the configured COS bucket, matching the
    `data = pd.read_csv(body)` step in the original notebook."""
    bucket = os.environ.get("IBM_COS_BUCKET")
    if not bucket:
        raise MissingCredentialsError("IBM_COS_BUCKET must be set to load data from COS.")

    cos_client = get_cos_client()
    body = cos_client.get_object(Bucket=bucket, Key=object_key)["Body"]
    if not hasattr(body, "__iter__"):
        body.__iter__ = type(body).__iter__  # pandas needs an iterable stream, matching the original notebook's fix
    return pd.read_csv(body)


def upload_predictions_to_cos(csv_path: str, object_key: str) -> None:
    """Uploads a predictions CSV back to the COS bucket, matching the
    `cos_client.upload_fileobj(...)` step in the original notebook."""
    bucket = os.environ.get("IBM_COS_BUCKET")
    if not bucket:
        raise MissingCredentialsError("IBM_COS_BUCKET must be set to upload results to COS.")

    cos_client = get_cos_client()
    with open(csv_path, "rb") as file_data:
        cos_client.upload_fileobj(Fileobj=file_data, Bucket=bucket, Key=object_key)
