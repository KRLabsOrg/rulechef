"""Prompt templates and builders for rule learning"""

import json
import os
from collections import defaultdict
from typing import Any

from rulechef.core import Correction, Dataset, Rule, RuleFormat, TaskType

try:
    from grex import RegExpBuilder

    _HAS_GREX = True
except ImportError:
    _HAS_GREX = False

_GREX_LOG = os.environ.get("RULECHEF_GREX_LOG") == "1"


# ============================================================================
# FORMAT EXAMPLES - CODE
# ============================================================================

CODE_EXAMPLE_EXTRACTION = """
For CODE format, provide a function that takes input dict and returns list of dicts:
```python
def extract(input_data):
    # input_data is dict with keys from input_schema
    # return list of dicts: [{"text": "...", "start": 0, "end": 10}, ...]
    import re
    spans = []
    # your logic here
    return spans
```
"""

CODE_EXAMPLE_CLASSIFICATION = """
For CODE format, provide a function that takes input dict and returns a string label:
```python
def extract(input_data):
    # input_data is dict with keys from input_schema
    # return string label (e.g. "POSITIVE", "SPAM")
    if "bad" in input_data["text"]:
        return "SPAM"
    return "HAM"
```
"""

CODE_EXAMPLE_TRANSFORMATION = """
For CODE format, provide a function that takes input dict and returns the transformed output:
```python
def extract(input_data):
    # input_data is dict with keys from input_schema
    # return transformed data (dict, string, etc)
    return input_data["text"].upper()
```
"""

CODE_EXAMPLE_NER = """
For CODE format, provide a function that extracts entities with their types:
```python
def extract(input_data):
    # input_data is dict with keys from input_schema
    # return list of entities with text, position, AND type
    import re
    entities = []
    text = input_data.get("text", "")

    # Example: Find email addresses (type: LABEL_A)
    for match in re.finditer(r'\\S+@\\S+\\.\\S+', text):
        entities.append({
            "text": match.group(),
            "start": match.start(),
            "end": match.end(),
            "type": "LABEL_A"  # IMPORTANT: Include entity type
        })
    return entities
```
"""

CODE_EXAMPLES = {
    TaskType.EXTRACTION: CODE_EXAMPLE_EXTRACTION,
    TaskType.CLASSIFICATION: CODE_EXAMPLE_CLASSIFICATION,
    TaskType.TRANSFORMATION: CODE_EXAMPLE_TRANSFORMATION,
    TaskType.NER: CODE_EXAMPLE_NER,
}


# ============================================================================
# FORMAT EXAMPLES - SPACY
# ============================================================================

SPACY_INTRO = """
For SPACY format, provide a JSON array of token patterns (spaCy Matcher format).
Each element of the array is a dict describing ONE token. The pattern matches a
contiguous sequence of tokens. Patterns are validated strictly: any key not listed
below makes the WHOLE rule invalid and it is discarded.

ALLOWED KEYS INSIDE A TOKEN DICT (this list is complete):
- Text:       TEXT, ORTH, LOWER, NORM, LEMMA, SHAPE, PREFIX, SUFFIX, LENGTH
- Linguistic: POS, TAG, MORPH, DEP, ENT_TYPE (only if spaCy NER is enabled)
- Boolean flags (value true/false):
              IS_ALPHA, IS_ASCII, IS_DIGIT, IS_LOWER, IS_UPPER, IS_TITLE, IS_PUNCT,
              IS_SPACE, IS_STOP, IS_SENT_START, LIKE_NUM, LIKE_URL, LIKE_EMAIL
- Quantifier: OP

A key's value is either a plain value, or a dict with EXACTLY ONE of these operators:
- {"IN": [..]}       value is one of the list
- {"NOT_IN": [..]}   value is none of the list
- {"REGEX": ".."}    value matches the regex (Python re, applied to ONE token)
- {"==": n}, {"!=": n}, {">=": n}, {"<=": n}, {">": n}, {"<": n}  (numeric, e.g. LENGTH)

OP values (this list is complete):
  "?"  0 or 1        "*"  0 or more      "+"  1 or more     "!"  negation (exactly 0)
  "{n}"  exactly n   "{n,m}"  n to m     "{n,}"  n or more  "{,m}"  0 to m

DO NOT WRITE                                   WRITE INSTEAD
{"OP": "*", "MIN": 1}                       -> {"OP": "+"}
{"OP": "+", "MAX": 3}  / "MIN"/"MAX" at all -> {"OP": "{1,3}"}
{"LOWER": {"NOT": {"IN": ["a", "b"]}}}      -> {"LOWER": {"NOT_IN": ["a", "b"]}}
{"NOT": {...}}  (no NOT key exists)         -> {"OP": "!"} on that token, or NOT_IN
{"START": true} / "END" / "^" / "$"         -> no anchors exist; use
                                               {"IS_SENT_START": true} on the first token
{"TEXT": "\\d+"}  (regex as plain value)    -> {"TEXT": {"REGEX": "^\\d+$"}}
{"TEXT": "New York"}  (multi-word value)    -> [{"TEXT": "New"}, {"TEXT": "York"}]
"content": {"pattern": [...]}               -> "content": [...]  (bare array)

Dependency matcher patterns are also supported. Use a list of dicts with:
- RIGHT_ID: Node id
- RIGHT_ATTRS: Token attrs (same keys and operators as above, but no OP)
- LEFT_ID: Parent node id (omit on the first/anchor node)
- REL_OP: Relation operator ("<", ">", "<<", ">>", ".", ";", ".*", ";*")
Dependency-based patterns do NOT require spaCy NER and work when use_spacy_ner=False.
"""

SPACY_EXAMPLE_EXTRACTION = """
SPACY extraction examples:

Example 1 - Extract 4-digit years:
{
  "name": "year_pattern",
  "format": "spacy",
  "content": "[{\\"SHAPE\\": \\"dddd\\"}]",
  "description": "Match 4-digit years like 1995, 2023"
}

Example 2 - Extract proper-name phrases:
{
  "name": "proper_noun_phrase",
  "format": "spacy",
  "content": "[{\\"POS\\": \\"PROPN\\", \\"OP\\": \\"+\\"}]",
  "description": "Match consecutive proper nouns"
}

Example 3 - Dependency matcher (verb with subject):
{
  "name": "verb_with_subject",
  "format": "spacy",
  "content": "[{\\"RIGHT_ID\\": \\"verb\\", \\"RIGHT_ATTRS\\": {\\"POS\\": \\"VERB\\"}}, {\\"LEFT_ID\\": \\"verb\\", \\"REL_OP\\": \\">\\", \\"RIGHT_ID\\": \\"subj\\", \\"RIGHT_ATTRS\\": {\\"DEP\\": \\"nsubj\\"}}]",
  "description": "Match a verb that has a nominal subject"
}

Example 4 - Extract money amounts:
{
  "name": "money_pattern",
  "format": "spacy",
  "content": "[{\\"LIKE_NUM\\": true}, {\\"LOWER\\": {\\"IN\\": [\\"dollar\\", \\"dollars\\", \\"usd\\", \\"euro\\", \\"euros\\"]}}]",
  "description": "Match amounts like '50 dollars'"
}
"""

SPACY_EXAMPLE_CLASSIFICATION = """
SPACY classification examples (use patterns to detect class indicators):

Example 1 - Detect urgency keywords:
{
  "name": "urgent_language",
  "format": "spacy",
  "content": "[{\\"LOWER\\": {\\"IN\\": [\\"urgent\\", \\"asap\\", \\"immediately\\", \\"emergency\\"]}}]",
  "description": "Detect urgent language -> classify as HIGH_PRIORITY"
}

Example 2 - Detect question patterns:
{
  "name": "question_pattern",
  "format": "spacy",
  "content": "[{\\"LOWER\\": {\\"IN\\": [\\"what\\", \\"where\\", \\"when\\", \\"who\\", \\"how\\", \\"why\\"]}}, {\\"OP\\": \\"*\\"}, {\\"IS_PUNCT\\": true, \\"TEXT\\": \\"?\\"}]",
  "description": "Detect questions -> classify as QUESTION"
}

Example 3 - Detect organization mentions:
{
  "name": "org_mention",
  "format": "spacy",
  "content": "[{\\"ENT_TYPE\\": \\"ORG\\"}]",
  "description": "Text mentions organization -> classify as BUSINESS"
}
"""

SPACY_EXAMPLE_OTHER = """
SPACY pattern examples:

Example 1 - Match noun phrases:
{
  "name": "noun_phrase",
  "format": "spacy",
  "content": "[{\\"POS\\": \\"DET\\", \\"OP\\": \\"?\\"}, {\\"POS\\": \\"ADJ\\", \\"OP\\": \\"*\\"}, {\\"POS\\": \\"NOUN\\"}]",
  "description": "Match noun phrases like 'the big house'"
}

Example 2 - Match email addresses:
{
  "name": "email_pattern",
  "format": "spacy",
  "content": "[{\\"LIKE_EMAIL\\": true}]",
  "description": "Match email addresses"
}
"""

SPACY_EXAMPLE_NER = """
SPACY NER examples (include output_template with entity type):

Example 1 - Title followed by 1-3 capitalized tokens:
{
  "name": "titled_name",
  "format": "spacy",
  "content": "[{\\"LOWER\\": {\\"IN\\": [\\"mr\\", \\"mrs\\", \\"dr\\"]}}, {\\"TEXT\\": \\".\\", \\"OP\\": \\"?\\"}, {\\"IS_TITLE\\": true, \\"IS_STOP\\": false, \\"OP\\": \\"{1,3}\\"}]",
  "output_template": {"text": "$0", "start": "$start", "end": "$end", "type": "LABEL_A"},
  "output_key": "entities",
  "description": "Matches titled names as LABEL_A entities"
}

Example 2 - Company line with acronym and legal form:
{
  "name": "company_line_acronym_legal_form",
  "format": "spacy",
  "content": "[{\\"IS_SENT_START\\": true, \\"LOWER\\": \\"company\\"}, {\\"ORTH\\": \\":\\"}, {\\"SHAPE\\": {\\"IN\\": [\\"XXX\\", \\"XXXX\\"]}, \\"LENGTH\\": {\\"<=\\": 4}}, {\\"LOWER\\": {\\"IN\\": [\\"inc.\\", \\"ltd.\\"]}}]",
  "output_template": {"text": "$0", "start": "$start", "end": "$end", "type": "LABEL_B"},
  "output_key": "entities",
  "description": "Matches 'Company:' at the start of a sentence, followed by a 3-4 letter uppercase acronym and a legal form as LABEL_B"
}"""

SPACY_EXAMPLE_NER_WITH_ENT_TYPE = """
Example 3 - Using spaCy NER (only because spaCy NER is enabled):
{
  "name": "org_entities",
  "format": "spacy",
  "content": "[{\\"ENT_TYPE\\": \\"ORG\\", \\"OP\\": \\"+\\"}]",
  "output_template": {"text": "$0", "start": "$start", "end": "$end", "type": "LABEL_C"},
  "output_key": "entities",
  "description": "Extract organizations as LABEL_C entities"
}
"""

SPACY_EXAMPLES = {
    TaskType.EXTRACTION: SPACY_EXAMPLE_EXTRACTION,
    TaskType.CLASSIFICATION: SPACY_EXAMPLE_CLASSIFICATION,
    TaskType.TRANSFORMATION: SPACY_EXAMPLE_OTHER,
    TaskType.NER: SPACY_EXAMPLE_NER,
}


# ============================================================================
# PROMPT GUIDANCE
# ============================================================================

RULE_QUALITY_GUIDE = """WHAT MAKES A GOOD RULE:
- PRECISION OVER RECALL: A rule that matches 10 things correctly beats one that matches 100 with 20 wrong. Never sacrifice precision for recall. Missing a match is fixable later; a wrong match poisons results.
- GENERALIZE, DON'T MEMORIZE: Rules run on unseen text. Match the *structure* of values, not the exact strings you see in training data.
- USE CONTEXT: The same string can mean different things. Match surrounding words/punctuation and use capture groups ($1) to extract just the value.
- ONE RULE, ONE PATTERN: Multiple focused rules beat one giant regex. Each rule should have a clear, testable reason to exist.
- THINK ADVERSARIALLY: Before writing a rule, ask "what else could this match?" If the answer isn't empty, narrow the pattern or add context.
"""

REGEX_TECHNIQUE_GUIDE = """REGEX SYNTAX REFERENCE:
- \\b word boundaries, (?:...) non-capturing groups, (a|b|c) alternation
- [A-Z] [a-z] \\d \\s character classes, +*?{n,m} quantifiers
- (?=...) lookahead, (?<=...) lookbehind — match context without consuming it
- (?i) case-insensitive flag

CAPTURE GROUPS ($1) vs FULL MATCH ($0):
- Use $0 in output_template when the entire regex match IS the value you want.
- Use $1 when you need surrounding context to disambiguate — put the value in a capture group.
  With "text": "$1", $start/$end auto-adjust to the group position automatically.

GOOD vs BAD PATTERNS (learn from these):

  BAD:  "\\d+"                       — matches every number in the text, most will be wrong type
  GOOD: "(\\d+)\\s*(?:kg|lbs|oz)"    — only numbers followed by weight units; $1 captures the number

  BAD:  "Alice|Bob|Tokyo"            — memorizes training strings, misses all unseen values
  GOOD: "(?:Mr|Mrs|Dr)\\.?\\s+([A-Z][a-z]+(?:\\s+[A-Z][a-z]+)*)" — captures names after titles

  BAD:  "[A-Z][a-z]+"               — matches any capitalized word (way too broad)
  GOOD: "(?:in|from|at|near)\\s+([A-Z][a-z]+(?:\\s+[A-Z][a-z]+)*)" — locations after prepositions

  BAD:  "\\b\\w+@\\w+\\.\\w+\\b"         — matches email-like strings but also "user@v1.0"
  GOOD: "(?:email|contact)[:\\s]+(\\S+@\\S+\\.\\w{2,})" — emails after a label; $1 captures address

  BAD:  one giant regex that handles 5 different sub-patterns
  GOOD: 5 separate rules, each handling one clear case with its own priority

IMPORTANT:
- Do NOT assume entities are capitalized; check the training data.
- Prefer structural patterns (\\d+, [A-Z][a-z]+) over memorized alternations.
- When multiple entity types share similar text, use surrounding context to disambiguate.
"""

SPACY_TECHNIQUE_GUIDE = """SPACY TECHNIQUES:
- Use POS tags (PROPN, NOUN, VERB) for linguistic patterns.
- Use DEP labels (nsubj, dobj, pobj) for syntactic relationships.
- Use SHAPE for structural patterns (e.g. "dddd" for years, "Xxxxx" for capitalized).
- Use IN for matching any of several values, NOT_IN to exclude values (there is no NOT key).
- Use OP for quantifiers ("?", "*", "+", "!", "{n}", "{n,m}", "{n,}", "{,m}"). Never MIN/MAX.
- There is no START/END anchor; use IS_SENT_START on the first token instead.
- Dependency matcher is powerful for verb-argument patterns.
- Do NOT use ENT_TYPE unless spaCy NER is explicitly enabled.
"""


# ============================================================================
# JSON RESPONSE SCHEMAS
# ============================================================================


def get_standard_response_schema(format_options: list[str]) -> str:
    """Get JSON schema for standard (non-schema-aware) tasks"""
    format_str = '" or "'.join(format_options)
    return f'''
Return JSON:
{{
  "analysis": "What patterns did you find?",
  "strategy": "Overall approach",
  "rules": [
    {{
      "name": "Short rule name",
      "description": "What this rule does",
      "format": "{format_str}",
      "content": "regex pattern OR python code",
      "priority": 1-10
    }}
  ],
  "deleted_rules": ["name_of_rule_to_remove (optional, only when replacing a bad rule)"]
}}
'''


def get_schema_aware_response_schema(
    format_options: list[str],
    primary_key: str,
    is_classification: bool = False,
    concise_reasoning: bool = False,
) -> str:
    """Get JSON schema for schema-aware tasks (NER, TRANSFORMATION, CLASSIFICATION)"""
    format_str = '" or "'.join(format_options)
    if len(format_options) == 1 and format_options[0] == "regex":
        pattern_desc = "regex pattern"
    elif len(format_options) == 1 and format_options[0] == "spacy":
        pattern_desc = "spaCy JSON pattern"
    else:
        pattern_desc = "regex pattern OR spaCy JSON pattern"

    if is_classification:
        template_example = f'{{"{primary_key}": "class_label_here"}}'
    else:
        template_example = (
            '{"text": "$0", "start": "$start", "end": "$end", "type": "LITERAL_OR_$VAR"}'
        )

    return f'''
Return JSON:
{{
  "analysis": "What patterns did you find? What went wrong in corrections?{" Respond in 1-2 sentences" if concise_reasoning else ""}",
  "strategy": "Overall approach{" in 1 sentence" if concise_reasoning else ""}",
  "note": "Every rule must include both output_template and output_key",
  "rules": [
    {{
      "name": "Short rule name",
      "description": "What this rule does",
      "format": "{format_str}",
      "pattern": "{pattern_desc}",
      "output_template": {template_example},
      "output_key": "{primary_key}",
      "priority": 1-10 (higher = more important),
      "reasoning": "Why this rule is needed"
    }}
  ],
  "deleted_rules": ["name_of_rule_to_remove (optional, only when replacing a bad rule)"]
}}
'''


# ============================================================================
# PROMPT BUILDER
# ============================================================================


class PromptBuilder:
    """Builds prompts for rule learning from composable parts"""

    def __init__(
        self,
        allowed_formats: list[RuleFormat],
        use_spacy_ner: bool = False,
        use_grex: bool = True,
        concise_reasoning: bool = False,
        regex_guide: str | None = None,
    ):
        self.allowed_formats = allowed_formats
        self.use_spacy_ner = use_spacy_ner
        self.use_grex = use_grex
        self.concise_reasoning = concise_reasoning
        self.regex_guide = regex_guide

    # ========================================
    # Main Prompt Builders
    # ========================================

    def build_synthesis_prompt(self, dataset: Dataset, max_rules: int) -> str:
        """Build the complete synthesis prompt"""
        parts = [
            self._build_task_header(dataset),
            self._build_training_data_section(dataset),
            self._build_data_evidence(dataset),
            self._build_feedback_section(dataset),
            self._build_existing_rules_section(dataset),
            self._build_task_instructions(dataset, max_rules),
            self._build_format_instructions(dataset.task.type),
            self._build_response_schema(dataset),
            self._build_format_examples(dataset.task.type),
            self._build_closing_instructions(),
        ]
        return "\n".join(parts)

    def build_refinement_prompt(
        self,
        current_rules: list[Rule],
        failures: list[dict],
        dataset: Dataset,
    ) -> str:
        """Build prompt for refining rules based on failures (schema-aware)"""
        rules_formatted = self._format_rules_with_feedback(current_rules, dataset)
        format_instructions = self._build_format_instructions(dataset.task.type)
        response_schema = self._build_response_schema(dataset)

        # Task-level feedback
        task_feedback_section = ""
        task_fb = dataset.get_feedback_for("task")
        if task_fb:
            lines = "\n".join(f"- {f.text}" for f in task_fb)
            task_feedback_section = f"\nUSER GUIDANCE (task-level feedback):\n{lines}\n"

        return f"""Refine the ruleset for this task while fixing the failures shown.

{self._build_task_header(dataset)}
{self._build_data_evidence(dataset)}
{task_feedback_section}
CURRENT RULES:
{rules_formatted or "None"}

FAILURES TO FIX (include these patterns in your updated rules):
{json.dumps(failures, indent=2)}

CRITICAL: Pay special attention to correction failures (is_correction: true) - these are user-verified mistakes.
Pay close attention to user feedback on specific rules — these are direct instructions from the user.

{format_instructions}

Return refined ruleset in the same JSON format (every rule must include both output_template and output_key):
{response_schema}
"""

    def build_generation_prompt(self, task: Any, seed: int = 0) -> str:
        """Build prompt for generating synthetic training examples"""
        return f"""Generate a realistic training example for this task:

Task: {task.name}
Description: {task.description}
Input schema: {task.input_schema}

Return JSON with input fields only.
Example #{seed + 1}:"""

    # ========================================
    # Section Builders
    # ========================================

    def _build_task_header(self, dataset: Dataset) -> str:
        """Build the task description header with schema and labels"""
        task = dataset.task

        # Get schema representation (uses Pydantic formatting if available)
        output_schema_str = task.get_schema_for_prompt()

        header = f"""Task: {task.name}
Description: {task.description}

Input schema: {task.input_schema}
Output schema:
{output_schema_str}
        """

        # Add label descriptions for NER/classification tasks
        labels = task.get_labels()
        if not labels:
            labels = self._derive_labels_from_data(dataset)
        if labels:
            header += f"\nAVAILABLE ENTITY TYPES: {labels}\n"
            header += "Rules MUST use one of these types in output_template.\n"

        return header

    def _build_training_data_section(self, dataset: Dataset) -> str:
        """Build section with training data (corrections and examples)"""
        parts = []

        # This will be filled by the learner with sampled data
        # We provide the format here
        parts.append("{{TRAINING_DATA}}")

        return "\n".join(parts)

    def _build_corrections_section(self, corrections: list[Correction]) -> str:
        """Build section showing corrections (failures to learn from)"""
        if not corrections:
            return ""

        lines = [f"CORRECTIONS (Learn from failures - {len(corrections)} shown):"]
        for corr in corrections:
            lines.append(f"\nInput: {json.dumps(corr.input)}")
            lines.append(f"Got (WRONG): {json.dumps(corr.model_output)}")
            lines.append(f"Expected (CORRECT): {json.dumps(corr.expected_output)}")
            if corr.feedback:
                lines.append(f"Feedback: {corr.feedback}")

        return "\n".join(lines)

    def _build_examples_section(self, examples: list[Any]) -> str:
        """Build section showing training examples"""
        if not examples:
            return ""

        lines = [f"\nTRAINING EXAMPLES ({len(examples)} shown):"]
        for ex in examples:
            lines.append(f"\nInput: {json.dumps(ex.input)}")
            lines.append(f"Output: {json.dumps(ex.expected_output)}")

        return "\n".join(lines)

    def _build_feedback_section(self, dataset: Dataset) -> str:
        """Build section with user feedback"""
        if not dataset.feedback:
            return ""

        lines = ["\n\nUSER FEEDBACK:"]
        for fb in dataset.feedback:
            lines.append(f"- {fb}")

        return "\n".join(lines)

    def _build_existing_rules_section(self, dataset: Dataset) -> str:
        """Build section showing existing rules with stats"""
        if not dataset.rules:
            return ""

        lines = [f"\n\nEXISTING RULES ({len(dataset.rules)} current):"]

        for rule in dataset.rules:
            success_rate = (
                f"{rule.successes / rule.times_applied * 100:.1f}%"
                if rule.times_applied > 0
                else "untested"
            )
            lines.append(f"\n- {rule.name} (priority {rule.priority}, success: {success_rate})")
            lines.append(f"  Format: {rule.format.value}")
            lines.append(
                f"  Pattern: {rule.content[:100]}{'...' if len(rule.content) > 100 else ''}"
            )
            lines.append(f"  Confidence: {rule.confidence:.2f}")

        lines.append("\nCONSIDER:")
        lines.append("- Refine existing high-performing rules")
        lines.append("- Fix or replace low-performing rules")
        lines.append("- Keep rules that work well")
        lines.append("- Add new rules for uncovered patterns")

        return "\n".join(lines)

    def _build_task_instructions(self, dataset: Dataset, max_rules: int) -> str:
        """Build the main task instructions"""
        action = "Update and refine" if dataset.rules else "Synthesize a complete"

        return f"""

YOUR TASK:
{action} ruleset (max {max_rules} rules) that:
1. Handles all corrections correctly (CRITICAL - these show failure modes)
2. Works on all examples
3. Respects user feedback
4. Is general and minimal (avoid redundant rules)

{RULE_QUALITY_GUIDE}

RULES CAN BE:"""

    def _build_format_instructions(self, task_type: TaskType) -> str:
        """Build instructions about allowed formats"""
        lines = []

        if RuleFormat.REGEX in self.allowed_formats:
            lines.append("- Regex patterns (for structured extraction)")
        if RuleFormat.CODE in self.allowed_formats:
            lines.append("- Python code (for complex logic)")
        if RuleFormat.SPACY in self.allowed_formats:
            lines.append("- spaCy token matcher patterns (for linguistic/NLP patterns)")

        lines.append("")
        lines.append(
            "IMPORTANT: You must ONLY use the allowed formats listed above. Do NOT generate rules in other formats."
        )
        if RuleFormat.CODE not in self.allowed_formats:
            lines.append(
                "IMPORTANT: Do NOT include Python/code rules. Only return the listed formats."
            )
        else:
            lines.append(
                "IMPORTANT: For CODE rules, write standard multi-line Python functions with proper indentation. Do NOT write one-liners."
            )
        if RuleFormat.SPACY not in self.allowed_formats:
            lines.append("IMPORTANT: Do NOT include spaCy rules. Only return the listed formats.")
        if RuleFormat.SPACY in self.allowed_formats:
            lines.append(
                "IMPORTANT: spaCy rules must be valid JSON arrays of token dicts (spaCy Matcher patterns). Do NOT include Python/spacy code; only JSON."
            )
            lines.append(
                "IMPORTANT: Before answering, check every key and OP value in every spaCy token dict against the ALLOWED KEYS and OP lists; any other key (e.g. MIN, MAX, NOT, START) invalidates the rule."
            )
            if not self.use_spacy_ner:
                lines.append(
                    "IMPORTANT: spaCy NER is disabled. Do NOT use ENT_TYPE or ENT_ID in spaCy patterns."
                )

        # Technique guides are format-specific; only include those that are allowed.
        if RuleFormat.REGEX in self.allowed_formats:
            lines.append("")
            lines.append(self.regex_guide or REGEX_TECHNIQUE_GUIDE)
        if RuleFormat.SPACY in self.allowed_formats:
            lines.append("")
            lines.append(SPACY_TECHNIQUE_GUIDE)

        return "\n".join(lines)

    def _build_response_schema(self, dataset: Dataset) -> str:
        """Build the expected JSON response schema"""
        format_options = self._get_format_options()
        is_schema_aware = dataset.task.type in (
            TaskType.NER,
            TaskType.TRANSFORMATION,
            TaskType.CLASSIFICATION,
        )

        if is_schema_aware:
            return self._build_schema_aware_section(dataset, format_options)
        else:
            return get_standard_response_schema(format_options)

    def _build_schema_aware_section(self, dataset: Dataset, format_options: list[str]) -> str:
        """Build prompt section for schema-aware tasks (NER, TRANSFORMATION, CLASSIFICATION)"""
        from rulechef.core import is_pydantic_schema

        is_classification = dataset.task.type == TaskType.CLASSIFICATION

        # Get output keys - handle both dict and Pydantic schemas
        if is_pydantic_schema(dataset.task.output_schema):
            output_keys = list(dataset.task.output_schema.model_fields.keys())
        else:
            output_keys = list(dataset.task.output_schema.keys())
        primary_key = output_keys[0] if output_keys else "entities"

        pattern_options = []
        if RuleFormat.REGEX in self.allowed_formats:
            pattern_options.append("regex pattern")
        if RuleFormat.SPACY in self.allowed_formats:
            pattern_options.append("spaCy token matcher JSON pattern")

        pattern_desc = " or ".join(pattern_options) if pattern_options else "pattern"

        # Get readable schema representation
        schema_str = dataset.task.get_schema_for_prompt()

        if is_classification:
            # Classification: output_template maps regex match to a label
            section = f"""

SCHEMA-AWARE RULES:
For this classification task, each rule matches a pattern and maps it to a label via output_template.

Output schema:
{schema_str}

Each rule needs:
- pattern: The {pattern_desc} to match (keywords, phrases, or patterns indicative of the class)
- output_template: A dict with the literal label value, e.g. {{"{primary_key}": "the_class_label"}}
- output_key: "{primary_key}"

IMPORTANT for classification:
- Each rule should target ONE class. The rule name should reflect the class.
- output_template must contain the LITERAL label string, not a regex variable.
  Example: output_template: {{"{primary_key}": "card_arrival"}}
- First matching rule wins, so order rules by priority (higher = checked first).
- Use (?i) for case-insensitive matching where appropriate.
"""
        else:
            # NER / TRANSFORMATION: output_template uses match variables
            template_vars = [
                "  - $0: Full match text",
                "  - $start: Start character offset",
                "  - $end: End character offset",
            ]
            if RuleFormat.REGEX in self.allowed_formats:
                template_vars.append("  - $1, $2, ...: Capture groups (regex only)")
            if RuleFormat.SPACY in self.allowed_formats:
                template_vars.append("  - $ent_type: Entity type from spaCy NER (spaCy only)")
                template_vars.append(
                    "  - $1.start/$1.end/$1.text: Token offsets/text within spaCy match"
                )

            context_matching_block = ""
            if RuleFormat.REGEX in self.allowed_formats:
                context_matching_block = """
$0 vs $1: Use $0 when the full match IS the value. Use a capture group ($1) when you
need surrounding context for disambiguation — $start/$end auto-adjust to the group.
  Example: "prefix(\\w+)" with "text": "$1" extracts only the captured part.
"""

            section = f"""

SCHEMA-AWARE RULES:
For this task, rules must include an output_template that maps matches to the output schema.

Output schema:
{schema_str}

Each rule needs:
- pattern: The {pattern_desc} to match
- output_template: JSON template for each match, using variables:
{os.linesep.join(template_vars)}
- output_key: Which output array to populate (e.g., "{primary_key}")
{context_matching_block}"""

        section += get_schema_aware_response_schema(
            format_options,
            primary_key,
            is_classification=is_classification,
            concise_reasoning=self.concise_reasoning,
        )

        return section

    def _derive_labels_from_data(self, dataset: Dataset) -> list[str]:
        """Derive label strings from expected_output in examples/corrections.

        This is a fallback when Task.get_labels() returns [] (common with dict schemas).
        """
        labels: set[str] = set()
        for item in list(dataset.examples) + list(dataset.corrections):
            output = getattr(item, "expected_output", None) or {}
            for key in ("entities", "spans"):
                entities = output.get(key, [])
                if not isinstance(entities, list):
                    continue
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    # Support a few common field names.
                    for field in ("type", "label", "tag"):
                        val = ent.get(field)
                        if isinstance(val, str) and val.strip():
                            labels.add(val.strip())
                            break
        return sorted(labels)

    # ========================================
    # grex helpers
    # ========================================

    def _grex_patterns(
        self, strings: list[str], context: str = "", skip_exact: bool = False
    ) -> list[str]:
        """Generate regex pattern hints from example strings using grex.

        Returns lines to append to evidence sections. Emits the exact
        pattern (alternation) unless skip_exact is True, and additionally
        emits a generalized structural pattern when the ratio heuristic
        detects real structure (< 0.7).
        """
        if not self.use_grex:
            return []
        if not _HAS_GREX:
            return []
        if len(strings) < 2:
            return []
        # grex can produce huge patterns that overfit or bloat the prompt; keep it bounded.
        unique: list[str] = []
        for s in strings:
            if not isinstance(s, str):
                continue
            normalized = " ".join(s.split())
            if not normalized:
                continue
            if normalized not in unique:
                unique.append(normalized)

        if len(unique) < 2:
            return []
        if len(unique) > 30:
            return []
        if any(len(s) > 80 for s in unique):
            return []
        if sum(len(s) for s in unique) > 1200:
            return []

        # Make grex deterministic: order-sensitive builders can vary with input order.
        unique = sorted(unique)
        try:
            exact = RegExpBuilder.from_test_cases(unique).without_anchors().build()
            generalized = (
                RegExpBuilder.from_test_cases(unique)
                .without_anchors()
                .with_conversion_of_digits()
                .with_conversion_of_repetitions()
                .build()
            )
            lines = []
            if not skip_exact:
                lines.append(f"  Exact pattern: {exact}")
            if generalized != exact and len(exact) > 0:
                ratio = len(generalized) / len(exact)
                if ratio < 0.7:
                    lines.append(f"  Structural pattern: {generalized}")
            if _GREX_LOG:
                label = f" {context}" if context else ""
                print(f"[rulechef][grex] used{label}")
            return lines
        except Exception:
            return []

    # ========================================
    # Context snippet helper
    # ========================================

    @staticmethod
    def _extract_context_snippet(item: Any, entity: dict, window: int = 20) -> str | None:
        """Extract a short context snippet around an entity from the source text.

        Returns a string like '...raised [$150 million] in funding...' or None
        if the source text or offsets are not available.
        """
        input_data = getattr(item, "input", None)
        if not input_data or not isinstance(input_data, dict):
            return None

        # Find the longest string value in input as source text
        source = ""
        for v in input_data.values():
            if isinstance(v, str) and len(v) > len(source):
                source = v
        if not source:
            return None

        start = entity.get("start")
        end = entity.get("end")
        text = entity.get("text", "")
        if start is None or end is None:
            return None
        try:
            start, end = int(start), int(end)
        except (ValueError, TypeError):
            return None
        if start < 0 or end > len(source) or start >= end:
            return None

        entity_text = source[start:end]
        # Use the actual span from source (more accurate than entity["text"])
        if not entity_text.strip():
            entity_text = text

        pre = source[max(0, start - window) : start]
        post = source[end : end + window]
        # Trim to word boundaries for readability
        if max(0, start - window) > 0:
            space_idx = pre.find(" ")
            if space_idx != -1:
                pre = pre[space_idx + 1 :]
            pre = "..." + pre
        if end + window < len(source):
            space_idx = post.rfind(" ")
            if space_idx != -1:
                post = post[:space_idx]
            post = post + "..."

        return f"{pre}[{entity_text}]{post}"

    # ========================================
    # Data evidence (task-type-aware)
    # ========================================

    def _build_data_evidence(self, dataset: Dataset) -> str:
        """Build data evidence section, dispatching by task type."""
        task_type = dataset.task.type
        if task_type == TaskType.NER:
            return self._build_ner_evidence(dataset)
        elif task_type == TaskType.EXTRACTION:
            return self._build_extraction_evidence(dataset)
        elif task_type == TaskType.CLASSIFICATION:
            return self._build_classification_evidence(dataset)
        elif task_type == TaskType.TRANSFORMATION:
            return self._build_transformation_evidence(dataset)
        return ""

    def _build_ner_evidence(self, dataset: Dataset) -> str:
        """Summarize entity strings seen in training data for NER tasks."""
        max_labels = 25
        max_strings_per_label = 15
        max_contexts_per_label = 5
        max_total_chars = 3000

        label_to_texts: dict[str, list[str]] = defaultdict(list)
        label_to_contexts: dict[str, list[str]] = defaultdict(list)
        saw_lowercase = False
        saw_multiword = False

        def _add(label: str, text: str):
            nonlocal saw_lowercase, saw_multiword
            if not label or not text:
                return
            normalized = " ".join(str(text).split())
            if not normalized:
                return
            if any(c.isalpha() for c in normalized) and normalized.lower() == normalized:
                saw_lowercase = True
            if " " in normalized.strip():
                saw_multiword = True
            existing = label_to_texts[label]
            if normalized in existing:
                return
            if len(existing) < max_strings_per_label:
                existing.append(normalized)

        for item in list(dataset.examples) + list(dataset.corrections):
            output = getattr(item, "expected_output", None) or {}
            entities = output.get("entities", [])
            if isinstance(entities, list):
                for ent in entities:
                    if not isinstance(ent, dict):
                        continue
                    label = ent.get("type") or ent.get("label") or ent.get("tag")
                    text = ent.get("text")
                    if isinstance(label, str) and isinstance(text, str):
                        _add(label.strip(), text)
                        # Collect context snippets
                        if len(label_to_contexts[label.strip()]) < max_contexts_per_label:
                            snippet = self._extract_context_snippet(item, ent)
                            if snippet and snippet not in label_to_contexts[label.strip()]:
                                label_to_contexts[label.strip()].append(snippet)

        if not label_to_texts:
            return ""

        labels = sorted(label_to_texts.keys())[:max_labels]
        lines = ["", "DATA EVIDENCE FROM TRAINING:"]
        for label in labels:
            vals = label_to_texts[label]
            preview = ", ".join(json.dumps(v) for v in vals)
            lines.append(f"- {label} ({len(vals)} unique): {preview}")
            lines.extend(self._grex_patterns(vals, context=f"NER:{label}"))
            contexts = label_to_contexts.get(label, [])
            if contexts:
                ctx_str = ", ".join(json.dumps(c) for c in contexts)
                lines.append(f"  In context: {ctx_str}")

        notes: list[str] = []
        if saw_lowercase:
            notes.append("Some entities are lowercase; do NOT assume capitalization.")
        if saw_multiword:
            notes.append(
                "Some entities contain multiple words; do NOT assume single-token matches."
            )
        if notes:
            lines.append("")
            lines.append("Note: " + " ".join(notes[:2]))

        lines.append("")
        lines.append("Computed patterns match training strings only; generalize carefully.")

        out = "\n".join(lines)
        if len(out) > max_total_chars:
            out = out[: max_total_chars - 3] + "..."
        return out

    def _build_extraction_evidence(self, dataset: Dataset) -> str:
        """Summarize extracted span texts for EXTRACTION tasks."""
        max_strings = 30
        max_contexts = 5
        max_total_chars = 2000

        texts: list[str] = []
        contexts: list[str] = []
        for item in list(dataset.examples) + list(dataset.corrections):
            output = getattr(item, "expected_output", None) or {}
            spans = output.get("spans", [])
            if not isinstance(spans, list):
                continue
            for span in spans:
                if not isinstance(span, dict):
                    continue
                text = span.get("text")
                if isinstance(text, str) and text.strip():
                    normalized = " ".join(text.split())
                    if normalized not in texts:
                        texts.append(normalized)
                        if len(texts) >= max_strings:
                            break
                # Collect context snippets
                if len(contexts) < max_contexts:
                    snippet = self._extract_context_snippet(item, span)
                    if snippet and snippet not in contexts:
                        contexts.append(snippet)

        if not texts:
            return ""

        lines = ["", "DATA EVIDENCE FROM TRAINING:"]
        preview = ", ".join(json.dumps(t) for t in texts)
        lines.append(f"- Extracted spans ({len(texts)} unique): {preview}")
        lines.extend(self._grex_patterns(texts, context="EXTRACTION:spans"))
        if contexts:
            ctx_str = ", ".join(json.dumps(c) for c in contexts)
            lines.append(f"  In context: {ctx_str}")
        lines.append("")
        lines.append("Computed patterns match training strings only; generalize carefully.")

        out = "\n".join(lines)
        if len(out) > max_total_chars:
            out = out[: max_total_chars - 3] + "..."
        return out

    def _build_classification_evidence(self, dataset: Dataset) -> str:
        """Summarize input texts grouped by label for CLASSIFICATION tasks."""
        max_labels = 20
        max_inputs_per_label = 10
        max_total_chars = 3000

        label_to_inputs: dict[str, list[str]] = defaultdict(list)

        text_field = dataset.task.text_field

        def _get_text(input_data: dict) -> str:
            if text_field and text_field in input_data:
                return str(input_data[text_field])
            for v in input_data.values():
                if isinstance(v, str):
                    return v
            return ""

        for item in list(dataset.examples) + list(dataset.corrections):
            output = getattr(item, "expected_output", None) or {}
            label = output.get("label") or output.get("class") or output.get("category")
            if not isinstance(label, str) or not label.strip():
                continue
            input_data = getattr(item, "input", None) or {}
            text = _get_text(input_data).strip()
            if not text:
                continue
            existing = label_to_inputs[label.strip()]
            if text not in existing and len(existing) < max_inputs_per_label:
                existing.append(text)

        if not label_to_inputs:
            return ""

        labels = sorted(label_to_inputs.keys())[:max_labels]
        lines = ["", "DATA EVIDENCE FROM TRAINING:"]
        for label in labels:
            inputs = label_to_inputs[label]
            preview = ", ".join(json.dumps(t[:80]) for t in inputs)
            lines.append(f"- {label} ({len(inputs)} examples): {preview}")
            lines.extend(
                self._grex_patterns([t[:80] for t in inputs], context=f"CLASSIFICATION:{label}")
            )

        lines.append("")
        lines.append("Computed patterns match training strings only; generalize carefully.")

        out = "\n".join(lines)
        if len(out) > max_total_chars:
            out = out[: max_total_chars - 3] + "..."
        return out

    def _build_transformation_evidence(self, dataset: Dataset) -> str:
        """Summarize output values per key for TRANSFORMATION tasks."""
        max_keys = 10
        max_values_per_key = 15
        max_total_chars = 3000

        key_to_values: dict[str, list[str]] = defaultdict(list)

        for item in list(dataset.examples) + list(dataset.corrections):
            output = getattr(item, "expected_output", None) or {}
            for key, value in output.items():
                if not isinstance(value, str) or not value.strip():
                    continue
                existing = key_to_values[key]
                normalized = " ".join(value.split())
                if normalized not in existing and len(existing) < max_values_per_key:
                    existing.append(normalized)

        if not key_to_values:
            return ""

        keys = sorted(key_to_values.keys())[:max_keys]
        lines = ["", "DATA EVIDENCE FROM TRAINING:"]
        for key in keys:
            vals = key_to_values[key]
            preview = ", ".join(json.dumps(v) for v in vals)
            lines.append(f"- {key} ({len(vals)} unique): {preview}")
            lines.extend(self._grex_patterns(vals, context=f"TRANSFORMATION:{key}"))

        lines.append("")
        lines.append("Computed patterns match training strings only; generalize carefully.")

        out = "\n".join(lines)
        if len(out) > max_total_chars:
            out = out[: max_total_chars - 3] + "..."
        return out

    def _build_format_examples(self, task_type: TaskType) -> str:
        """Build examples for each allowed format"""
        parts = []

        if RuleFormat.CODE in self.allowed_formats:
            example = CODE_EXAMPLES.get(task_type, CODE_EXAMPLE_EXTRACTION)
            parts.append(example)

        if RuleFormat.SPACY in self.allowed_formats:
            parts.append(SPACY_INTRO)
            example = SPACY_EXAMPLES.get(task_type, SPACY_EXAMPLE_OTHER)
            parts.append(example)
            if task_type == TaskType.NER and self.use_spacy_ner:
                parts.append(SPACY_EXAMPLE_NER_WITH_ENT_TYPE)

        return "\n".join(parts)

    def _build_closing_instructions(self) -> str:
        """Build closing instructions for the prompt"""
        return """
Focus on learning from CORRECTIONS - they show exactly what went wrong!

IMPORTANT: Return ONLY valid JSON. Ensure:
- All strings use double quotes and are properly escaped
- All braces and brackets are balanced
- No trailing commas
- Response is complete (not truncated)
"""

    # ========================================
    # Utilities
    # ========================================

    def _get_format_options(self) -> list[str]:
        """Get list of format option strings"""
        options = ["regex"]
        if RuleFormat.CODE in self.allowed_formats:
            options.append("code")
        if RuleFormat.SPACY in self.allowed_formats:
            options.append("spacy")
        return options

    def _format_rules_with_feedback(self, rules: list[Rule], dataset: "Dataset") -> str:
        """Format rules with any attached user feedback."""
        lines = []
        for i, rule in enumerate(rules, 1):
            lines.append(f"{i}. {rule.name}")
            lines.append(f"   Format: {rule.format.value}")
            lines.append(f"   Priority: {rule.priority}")
            lines.append(f"   Content: {rule.content}")
            if rule.output_template:
                lines.append(f"   Output template: {json.dumps(rule.output_template)}")
            if rule.output_key:
                lines.append(f"   Output key: {rule.output_key}")
            # Attach rule-level feedback
            rule_fb = dataset.get_feedback_for("rule", rule.id)
            if rule_fb:
                for fb in rule_fb:
                    lines.append(f"   *** USER FEEDBACK: {fb.text}")
        return "\n".join(lines)
