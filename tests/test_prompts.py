from unittest.mock import MagicMock

from rulechef.core import Dataset, Example, RuleFormat, Task, TaskType
from rulechef.engine import RuleChef
from rulechef.prompts import REGEX_TECHNIQUE_GUIDE, PromptBuilder, get_schema_aware_response_schema


def test_prompt_derives_labels_and_includes_evidence_for_dict_schema():
    task = Task(
        name="NER",
        description="Extract entities from text",
        input_schema={"text": "str"},
        output_schema={"entities": "list[dict]"},
        type=TaskType.NER,
    )
    dataset = Dataset(
        name="test",
        task=task,
        examples=[
            Example(
                id="ex1",
                input={"text": "KR Labs is a company"},
                expected_output={
                    "entities": [{"text": "KR Labs", "start": 0, "end": 7, "type": "ORG"}]
                },
                source="human_labeled",
            )
        ],
    )

    builder = PromptBuilder(allowed_formats=[RuleFormat.REGEX], use_spacy_ner=False)
    prompt = builder.build_synthesis_prompt(dataset, max_rules=5)

    # Output schema is always present.
    assert "Output schema:" in prompt
    assert str(task.output_schema) in prompt

    # Labels are derived from training data when the schema doesn't encode them.
    assert "AVAILABLE ENTITY TYPES: ['ORG']" in prompt
    assert "Rules MUST use one of these types in output_template." in prompt

    # Evidence section is present and bounded.
    assert "DATA EVIDENCE FROM TRAINING:" in prompt
    assert "- ORG" in prompt
    assert '"KR Labs"' in prompt

    # Hardcoded PER/ORG examples should not be present.
    assert "NER RULE EXAMPLES" not in prompt
    assert "corporate_suffixes" not in prompt

    # Regex guidance should appear; spaCy guidance should not.
    assert "REGEX SYNTAX REFERENCE:" in prompt
    assert "SPACY TECHNIQUES:" not in prompt


def test_prompt_includes_grex_patterns_when_available():
    import importlib.util

    has_grex = bool(importlib.util.find_spec("grex"))

    task = Task(
        name="NER",
        description="Extract entities from text",
        input_schema={"text": "str"},
        output_schema={"entities": "list[dict]"},
        type=TaskType.NER,
    )
    dataset = Dataset(
        name="test",
        task=task,
        examples=[
            Example(
                id="ex1",
                input={"text": "KR Labs is a company"},
                expected_output={
                    "entities": [{"text": "KR Labs", "start": 0, "end": 7, "type": "ORG"}]
                },
                source="human_labeled",
            ),
            Example(
                id="ex2",
                input={"text": "Acme Corp is hiring"},
                expected_output={
                    "entities": [{"text": "Acme Corp", "start": 0, "end": 9, "type": "ORG"}]
                },
                source="human_labeled",
            ),
        ],
    )

    builder = PromptBuilder(allowed_formats=[RuleFormat.REGEX], use_spacy_ner=False, use_grex=True)
    prompt = builder.build_synthesis_prompt(dataset, max_rules=5)

    # grex output should only appear if the dependency is installed.
    if has_grex:
        assert "Exact pattern:" in prompt
    else:
        assert "Exact pattern:" not in prompt


def test_concise_reasoning_is_opt_in():
    default = get_schema_aware_response_schema(["regex"], "entities")
    concise = get_schema_aware_response_schema(["regex"], "entities", concise_reasoning=True)
    assert "Respond in 1-2 sentences" not in default
    assert "Respond in 1-2 sentences" in concise
    assert "in 1 sentence" in concise

def test_custom_regex_guide_replaces_default():
    builder = PromptBuilder(allowed_formats=[RuleFormat.REGEX], regex_guide="CUSTOM GUIDE")
    instructions = builder._build_format_instructions(TaskType.NER)
    assert "CUSTOM GUIDE" in instructions
    assert REGEX_TECHNIQUE_GUIDE not in instructions

def test_default_regex_guide_when_none():
    builder = PromptBuilder(allowed_formats=[RuleFormat.REGEX])
    assert REGEX_TECHNIQUE_GUIDE in builder._build_format_instructions(TaskType.NER)

def test_regex_guide_reaches_prompt_builder(tmp_path):
    task = Task(
        name="NER",
        description="Extract entities from text",
        input_schema={"text": "str"},
        output_schema={"entities": "list[dict]"},
        type=TaskType.NER,
    )
    chef = RuleChef(task = task, client=MagicMock(), storage_path=str(tmp_path), regex_guide="CUSTOM GUIDE")
    assert chef.learner.prompt_builder.regex_guide == "CUSTOM GUIDE"
