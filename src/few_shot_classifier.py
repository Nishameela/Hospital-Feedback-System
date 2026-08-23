"""
IBM Watson Machine Learning few-shot classification -- reconstructed from
the original project report, which used a FLAN-T5-XXL foundation model
(zero/few-shot, no fine-tuning) to route feedback text into a department
category.

IMPORTANT -- unverified in this reconstruction: the original report's own
"Challenges Faced" section already flagged that flan-t5-xxl was scheduled
for deprecation by IBM after July 2025. This code is a faithful
reconstruction of the report's approach, but it has NOT been executed
against a live IBM Watson Machine Learning instance while rebuilding this
repo (no IBM Cloud credentials or network access were available to do
so) -- the model id below may need to be swapped for whatever foundation
model IBM currently offers before this runs successfully. Check
`Model.get_model_specs()` or the watsonx.ai model catalog for the current
list before relying on this path; the local baseline classifier
(src/baseline_classifier.py) has no such dependency and is verified
working.

Required environment variables:
    IBM_WATSON_APIKEY      -- IBM Cloud API key
    IBM_WATSON_URL         -- e.g. https://us-south.ml.cloud.ibm.com
    IBM_WATSON_PROJECT_ID  -- watsonx.ai / WML project id
"""
import os

CATEGORIES = ["Staff", "Pharmacy", "Facilities", "Doctor", "Administration"]

# A small set of hand-picked feedback -> category pairs used as the few-shot
# context in every prompt, matching the report's "few-shot prompt generation"
# step. Kept short deliberately -- more examples costs more tokens per call
# for marginal gain once the model has one clear example per category.
FEW_SHOT_EXAMPLES = [
    {"input": "Follow-up explanation was clear.", "category": "Doctor"},
    {"input": "Parking was unavailable.", "category": "Facilities"},
    {"input": "Long queue at pharmacy counter.", "category": "Pharmacy"},
    {"input": "Front desk staff were rude.", "category": "Staff"},
    {"input": "Billing statement was confusing.", "category": "Administration"},
]

INSTRUCTION = (
    "Classify the following patient feedback into exactly one category: "
    f"{', '.join(CATEGORIES)}. Respond with only the category name.\n\n"
)


class MissingCredentialsError(RuntimeError):
    """Raised when a required IBM Watson environment variable isn't set."""


def _get_model():
    # Imported lazily so this module can be imported (and its prompt-building
    # logic unit-tested) without the ibm-watson-machine-learning package
    # installed, since it's an optional dependency (see requirements.txt).
    from ibm_watson_machine_learning.foundation_models import Model
    from ibm_watson_machine_learning.foundation_models.utils.enums import ModelTypes

    api_key = os.environ.get("IBM_WATSON_APIKEY")
    url = os.environ.get("IBM_WATSON_URL")
    project_id = os.environ.get("IBM_WATSON_PROJECT_ID")
    if not (api_key and url and project_id):
        raise MissingCredentialsError(
            "IBM_WATSON_APIKEY, IBM_WATSON_URL, and IBM_WATSON_PROJECT_ID must all be "
            "set to use the IBM Watson few-shot path. For a no-credentials-needed demo, "
            "use the local baseline classifier instead (see src/baseline_classifier.py)."
        )

    return Model(
        model_id=ModelTypes.FLAN_T5_XXL,
        credentials={"apikey": api_key, "url": url},
        project_id=project_id,
    )


def build_prompt(feedback_text: str) -> str:
    """Assembles instruction + few-shot examples + the feedback to classify,
    matching the report's `prompt = instruction + few_shot_examples + user_input`."""
    examples_block = "\n".join(
        f'Feedback: "{ex["input"]}"\nCategory: {ex["category"]}' for ex in FEW_SHOT_EXAMPLES
    )
    return f'{INSTRUCTION}{examples_block}\n\nFeedback: "{feedback_text}"\nCategory:'


def classify(feedback_text: str) -> str:
    """Classifies a single feedback string via the FLAN-T5-XXL few-shot
    prompt. Raises MissingCredentialsError if IBM Watson isn't configured."""
    model = _get_model()
    prompt = build_prompt(feedback_text)
    response = model.generate(prompt)
    # The report's generate() call returns provider-specific response
    # shapes across ibm-watson-machine-learning versions; unwrap defensively.
    if isinstance(response, dict):
        return response.get("results", [{}])[0].get("generated_text", "").strip()
    return str(response).strip()


def classify_batch(feedback_texts: list[str]) -> list[str]:
    return [classify(text) for text in feedback_texts]
