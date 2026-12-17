"""Rule execution - applies rules to input data"""

import json
import re
import signal
import threading
from typing import Any

from rulechef.core import DEFAULT_OUTPUT_KEYS, Rule, RuleFormat, Span, TaskType

try:
    import regex as _regex_mod  # supports a matching timeout (catastrophic backtracking guard)
except ImportError:
    _regex_mod = None

# Wall-clock budget for a single rule on a single document. LLM-written rules
# can contain infinite loops or exponentially-backtracking patterns; without a
# bound, one bad rule freezes the whole evaluation loop.
RULE_TIMEOUT_S = 3.0
# A regex rule is disabled for the rest of the run after this many timeouts.
MAX_RULE_TIMEOUTS = 3
# Whitespace & punctuation trimmed from span edges when trim_span_edges=True.
# "." is left out on purpose because it might belong to entities such as "YYZ Inc."
SPAN_TRIM_CHARS = " \t\n\r\f\v" + ",;:!?\"'()[]{}<>" + "„“”‚‘’»«"
# An edge bracket/quote should be kept if its partner is inside the span.
_SPAN_PAIRS: tuple[tuple[str, str],] = (
    ("(", ")"),
    ("[", "]"),
    ("{", "}"),
    ("<", ">"),
    ("“", "”"),
    ("„", "“"),
    ("‚", "‘"),
    ("‘", "’"),
    ("«", "»"),
    ("»", "«"),
    ('"', '"'),
    ("'", "'"),
)


class _RuleTimeout(Exception):
    pass


class _code_rule_alarm:
    """SIGALRM-based wall-clock guard for code-rule execution.

    Interrupts pure-Python infinite loops (signal handlers fire between
    bytecodes). Only active on the main thread; a no-op elsewhere.
    """

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.active = False

    def __enter__(self):
        if threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGALRM"):
            self._old = signal.signal(signal.SIGALRM, self._raise)
            signal.setitimer(signal.ITIMER_REAL, self.seconds)
            self.active = True
        return self

    @staticmethod
    def _raise(_signum, _frame):
        raise _RuleTimeout()

    def __exit__(self, *exc):
        if self.active:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self._old)
        return False


def substitute_template(
    template: dict[str, Any],
    match_text: str,
    start: int,
    end: int,
    groups: tuple = (),
    ent_type: str | None = None,
    ent_label: str | None = None,
    token_spans: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Substitute template variables with actual values from a match.

    Args:
        template: Output template dict with variable placeholders.
        match_text: The full matched text ($0).
        start: Start character offset ($start).
        end: End character offset ($end).
        groups: Regex capture groups ($1, $2, ...).
        ent_type: spaCy entity type string ($ent_type).
        ent_label: spaCy entity label string ($ent_label).
        token_spans: Per-token span dicts for spaCy dependency matches
            ($1.text, $1.start, $1.end, etc.).

    Returns:
        Dict with all template variables replaced by their actual values.

    Variables:
    - $0: Full match text
    - $1, $2, ...: Capture groups
    - $start: Start character offset
    - $end: End character offset
    - $ent_type: Entity type (spaCy only)
    - $ent_label: Entity label (spaCy only)
    """
    result = {}
    for key, value in template.items():
        if isinstance(value, str):
            # Substitute variables
            if value == "$0":
                result[key] = match_text
            elif value == "$start":
                result[key] = start
            elif value == "$end":
                result[key] = end
            elif value == "$ent_type" and ent_type:
                result[key] = ent_type
            elif value == "$ent_label" and ent_label:
                result[key] = ent_label
            elif value.startswith("$") and value[1:].isdigit():
                # Capture group reference
                group_idx = int(value[1:])
                if group_idx == 0:
                    result[key] = match_text
                elif groups and 0 < group_idx <= len(groups):
                    result[key] = groups[group_idx - 1] or ""
                else:
                    result[key] = ""
            else:
                token_match = re.match(r"^\$(\d+)\.(start|end|text)$", value)
                if token_match:
                    token_idx = int(token_match.group(1))
                    token_attr = token_match.group(2)
                    if token_idx == 0:
                        if token_attr == "start":
                            result[key] = start
                        elif token_attr == "end":
                            result[key] = end
                        else:
                            result[key] = match_text
                    elif token_spans and 0 < token_idx <= len(token_spans):
                        token_value = token_spans[token_idx - 1].get(token_attr)
                        result[key] = token_value if token_value is not None else ""
                    else:
                        result[key] = ""
                else:
                    # Literal string (may contain inline substitutions)
                    substituted = value
                    substituted = substituted.replace("$0", match_text)
                    substituted = substituted.replace("$start", str(start))
                    substituted = substituted.replace("$end", str(end))
                    if ent_type:
                        substituted = substituted.replace("$ent_type", ent_type)
                    if ent_label:
                        substituted = substituted.replace("$ent_label", ent_label)
                    for i, g in enumerate(groups, 1):
                        substituted = substituted.replace(f"${i}", g or "")
                    if token_spans:
                        for i, token in enumerate(token_spans, 1):
                            substituted = substituted.replace(
                                f"${i}.start", str(token.get("start", ""))
                            )
                            substituted = substituted.replace(
                                f"${i}.end", str(token.get("end", ""))
                            )
                            substituted = substituted.replace(
                                f"${i}.text", str(token.get("text", ""))
                            )
                    result[key] = substituted
        elif isinstance(value, dict):
            # Nested dict - recurse
            result[key] = substitute_template(
                value,
                match_text,
                start,
                end,
                groups,
                ent_type,
                ent_label,
                token_spans,
            )
        else:
            # Literal value (int, bool, etc.)
            result[key] = value

    # Fix start/end when text comes from a capture group ($1, $2, ...):
    # $start/$end refer to the full match, but the text is from the group.
    # Recalculate so start/end match the actual text position.
    if (
        "text" in result
        and "start" in result
        and "end" in result
        and isinstance(result["text"], str)
        and isinstance(result["start"], int)
        and result["text"]
        and result["text"] != match_text
    ):
        offset = match_text.lower().find(result["text"].lower())
        if offset >= 0:
            result["start"] = start + offset
            result["end"] = result["start"] + len(result["text"])
    return result


def _closing_inside(ch: str, rest: str) -> bool:
    """True if ch opens a pair whose closing partner is in rest."""
    return any(ch == opening and closing in rest for opening, closing in _SPAN_PAIRS)


def _opening_inside(ch: str, rest: str) -> bool:
    """True if ch closes a pair whose opening partner is in rest."""
    return any(ch == closing and opening in rest for opening, closing in _SPAN_PAIRS)


def _trim_span_edges(span: Any) -> None:
    """Strip whitespace/punctuation from span edges, keeping offsets in sync.
    A closing/ opening bracket/quote is kept if its opening partner is inside the span.
    """
    if isinstance(span, Span):
        text, start, end = span.text, span.start, span.end
    elif isinstance(span, dict):
        text, start, end = span.get("text"), span.get("start"), span.get("end")
    else:
        return
    if not (isinstance(text, str) and isinstance(start, int) and end == start + len(text)):
        return

    left, right = 0, len(text)
    while (
        left < right
        and text[left] in SPAN_TRIM_CHARS
        and not _closing_inside(text[left], text[left + 1 : right])
    ):
        left += 1
    while (
        right > left
        and text[right - 1] in SPAN_TRIM_CHARS
        and not _opening_inside(text[right - 1], text[left : right - 1])
    ):
        right -= 1
    if left == right or (left, right) == (0, len(text)):
        return
    text, start, end = text[left:right], start + left, start + right
    if isinstance(span, Span):
        span.text, span.start, span.end = text, start, end
    else:
        span.update(text=text, start=start, end=end)


class RuleExecutor:
    """Executes rules against input data"""

    OVERLAP_STRATEGIES = (None, "longest")

    def __init__(
        self,
        use_spacy_ner: bool = False,
        overlap_strategy: str | None = None,
        cross_type_overlaps: bool = False,
        spacy_model: str = "en_core_web_sm",
        trim_span_edges: bool = False,
    ):
        """Initialize the rule executor.

        Args:
            use_spacy_ner: If True, run spaCy's NER pipeline during rule
                execution so that ENT_TYPE/ENT_ID patterns are available.
            overlap_strategy: Strategy for handling overlapping matches.
                None (default): keeps the default behavior (exact position, or IoU > 0.7 within the same type). Output is in rule priority order.
                "longest": keep the longest match among overlapping spans. On equal lengths, the higher priority rule wins. Output is sorted by start position.
            cross_type_overlaps: If True, spans of different types also count as overlapping. Has no effect when overlap_strategy is None.
            spacy_model: Name of the spaCy model to load (default: "en_core_web_sm").
            trim_span_edges: If True, strip whitespace and punctuation (SPAN_TRIM_CHARS) from the edges of every span a rule returns, keeping text, start, and
                end in sync. A bracket or quote is kept if its partner is inside a span. Default False keeps spans as matched.
        """

        self.check_overlap_strategy(overlap_strategy)
        self._nlp = None  # Lazy-loaded spaCy model
        self.use_spacy_ner = use_spacy_ner
        self.overlap_strategy = overlap_strategy
        self.cross_type_overlaps = cross_type_overlaps
        self.spacy_model = spacy_model
        self.trim_span_edges = trim_span_edges
        self._timeout_counts = {}

    @classmethod
    def check_overlap_strategy(cls, strategy: str | None) -> None:
        """Raise ValueError if overlap_strategy is not supported."""
        if strategy not in cls.OVERLAP_STRATEGIES:
            raise ValueError(
                f"Invalid overlap_strategy: {strategy}. Must be one of {cls.OVERLAP_STRATEGIES}"
            )

    def apply_rules(
        self,
        rules: list[Rule],
        input_data: dict,
        task_type: TaskType | None = None,
        text_field: str | None = None,
    ) -> dict:
        """Apply rules to input and return aggregated output.

        Rules are sorted by priority and applied sequentially. Results are
        deduplicated by span position. If a rule has no output_key, it is
        inferred from task_type using DEFAULT_OUTPUT_KEYS.

        Args:
            rules: List of rules to apply.
            input_data: Input data dict.
            task_type: Task type for inferring the default output_key.
            text_field: Input key to use for regex/spaCy matching.

        Returns:
            Output dict with results keyed by output_key (e.g. 'entities',
            'spans', 'label'). Empty dict if no rules matched.
        """
        # Sort by priority
        sorted_rules = sorted(rules, key=self._rule_sort_key)

        # Get default output key for this task type
        default_key = DEFAULT_OUTPUT_KEYS.get(task_type, "spans") if task_type else "spans"

        output = {}

        for rule in sorted_rules:
            try:
                results = self.execute_rule(rule, input_data, text_field)
                if not results:
                    continue

                # Determine output key: use rule's key or default from task type
                output_key = rule.output_key or default_key

                # Handle classification specially (single label, not list).
                # Rules are pre-sorted by priority then validated precision,
                # so the first label wins; attribution is kept for audit.
                if task_type == TaskType.CLASSIFICATION:
                    label = self._normalize_label(results)
                    if label is not None and "label" not in output:
                        output["label"] = label
                        output["rule_id"] = rule.id
                        output["rule_name"] = rule.name
                    continue

                # For list results, aggregate into output_key
                if output_key:
                    if output_key not in output:
                        output[output_key] = []

                    if isinstance(results, list):
                        normalized = []
                        for res in results:
                            if isinstance(res, Span):
                                normalized.append(res.to_dict())
                            else:
                                normalized.append(res)
                        # Stamp rule attribution on each dict result
                        for res in normalized:
                            if isinstance(res, dict):
                                res["rule_id"] = rule.id
                                res["rule_name"] = rule.name
                        # Respect rule priority: skip duplicates by position
                        for res in normalized:
                            if (
                                isinstance(res, dict)
                                and "start" in res
                                and "end" in res
                                and any(
                                    isinstance(existing, dict)
                                    and existing.get("start") == res.get("start")
                                    and existing.get("end") == res.get("end")
                                    for existing in output[output_key]
                                )
                            ):
                                continue
                            output[output_key].append(res)
                    else:
                        normalized = results.to_dict() if isinstance(results, Span) else results
                        # Stamp rule attribution
                        if isinstance(normalized, dict):
                            normalized["rule_id"] = rule.id
                            normalized["rule_name"] = rule.name
                        if not (
                            isinstance(normalized, dict)
                            and "start" in normalized
                            and "end" in normalized
                            and any(
                                isinstance(existing, dict)
                                and existing.get("start") == normalized.get("start")
                                and existing.get("end") == normalized.get("end")
                                for existing in output[output_key]
                            )
                        ):
                            output[output_key].append(normalized)
                else:
                    # TRANSFORMATION: merge dict results directly
                    if isinstance(results, dict):
                        for k, v in results.items():
                            if isinstance(v, list):
                                for item in v:
                                    if isinstance(item, dict):
                                        item["rule_id"] = rule.id
                                        item["rule_name"] = rule.name
                            if k not in output:
                                output[k] = v
                            elif isinstance(output[k], list) and isinstance(v, list):
                                output[k].extend(v)
                    elif task_type == TaskType.TRANSFORMATION:
                        print(
                            f"   ⚠ Transformation rule '{rule.name}' returned list without output_key; skipping."
                        )
            except Exception:
                pass

        # Deduplicate array fields
        for key, value in output.items():
            if isinstance(value, list) and value:
                if self.overlap_strategy:
                    value = self._resolve_overlaps(value)
                output[key] = self._deduplicate_dicts(value)

        return output

    def execute_rule(self, rule: Rule, input_data: dict, text_field: str | None = None) -> Any:
        """Execute a single rule against input data.

        Args:
            rule: The rule to execute.
            input_data: Input data dict.
            text_field: Input key to use for regex/spaCy matching.

        Returns:
            List of Span or dict results for regex/spaCy rules, or
            arbitrary return value from code rules. Empty list on no match.
        """
        if rule.format == RuleFormat.REGEX:
            results = self._execute_regex_rule(rule, input_data, text_field)
        elif rule.format == RuleFormat.CODE:
            results = self._execute_code_rule(rule, input_data)
        elif rule.format == RuleFormat.SPACY:
            results = self._execute_spacy_rule(rule, input_data, text_field)
        else:
            return []
        if self.trim_span_edges and isinstance(results, list):
            for item in results:
                _trim_span_edges(item)
        return results

    def _execute_regex_rule(
        self, rule: Rule, input_data: dict, text_field: str | None = None
    ) -> Any:
        """Execute regex rule.

        Uses the third-party ``regex`` module with a matching timeout when
        available, so a catastrophically-backtracking pattern aborts after
        RULE_TIMEOUT_S instead of hanging the evaluation loop (stdlib ``re``
        matching runs in C and cannot be interrupted by signals).
        """
        text = self._select_text(input_data, text_field)
        if self._timeout_counts.get(rule.content, 0) >= MAX_RULE_TIMEOUTS:
            return []
        if _regex_mod is not None:
            try:
                pattern = _regex_mod.compile(rule.content)
                matches = list(pattern.finditer(text, timeout=RULE_TIMEOUT_S))
            except TimeoutError:
                n = self._timeout_counts.get(rule.content, 0) + 1
                self._timeout_counts[rule.content] = n
                if n >= MAX_RULE_TIMEOUTS:
                    print(
                        f"   ⚠ Rule '{rule.name}' timed out ({RULE_TIMEOUT_S}s) on {n} documents — "
                        "disabled for the rest of this run"
                    )
                else:
                    print(f"   ⚠ Rule '{rule.name}' timed out ({RULE_TIMEOUT_S}s) — skipping")
                return []
            except _regex_mod.error:
                # Pattern valid for re but not regex module — fall back
                pattern = re.compile(rule.content)
                matches = pattern.finditer(text)
        else:
            pattern = re.compile(rule.content)
            matches = pattern.finditer(text)

        results = []
        for match in matches:
            match_text = match.group()
            start = match.start()
            end = match.end()
            # Skip zero-length matches as they produce empty spans
            if start == end:
                continue
            groups = match.groups()

            if rule.output_template:
                templated = substitute_template(
                    rule.output_template,
                    match_text,
                    start,
                    end,
                    groups,
                )
                # Skip matches whose captured text is empty (optional group didn't return anything)
                if "text" in templated and not str(templated["text"]).strip():
                    continue
                results.append(templated)
            else:
                results.append(
                    Span(
                        text=match_text,
                        start=start,
                        end=end,
                        score=rule.confidence,
                    )
                )

        return results

    _SAFE_BUILTINS: dict[str, Any] = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "type": type,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
    }

    def _execute_code_rule(self, rule: Rule, input_data: dict) -> Any:
        """Execute code rule under a wall-clock budget.

        LLM-written code can contain accidental infinite loops; the alarm
        interrupts them after RULE_TIMEOUT_S so one bad rule cannot freeze
        the whole evaluation loop.
        """
        try:
            namespace = {"__builtins__": self._SAFE_BUILTINS, "Span": Span, "re": re}
            with _code_rule_alarm(RULE_TIMEOUT_S):
                exec(rule.content, namespace)
                extract_func = namespace.get("extract")
                if extract_func:
                    return extract_func(input_data)
        except _RuleTimeout:
            print(f"   ⚠ Code rule '{rule.name}' timed out ({RULE_TIMEOUT_S}s) — skipping")
        except Exception:
            pass
        return None

    def _execute_spacy_rule(
        self, rule: Rule, input_data: dict, text_field: str | None = None
    ) -> Any:
        """Execute spaCy token matcher rule."""
        try:
            import spacy
            from spacy.matcher import DependencyMatcher, Matcher

            # Lazy load spaCy model
            if self._nlp is None:
                try:
                    self._nlp = spacy.load(self.spacy_model)
                except OSError:
                    print(f"   ⚠ spaCy model not found, downloading {self.spacy_model}...")
                    from spacy.cli import download

                    download(self.spacy_model)
                    self._nlp = spacy.load(self.spacy_model)
                if self.use_spacy_ner and "ner" not in self._nlp.pipe_names:
                    print(
                        f"   ⚠ use_spacy_ner=True, but spaCy model {self.spacy_model} has no "
                        "'ner' component."
                    )

            # content may be stored as string or list
            if isinstance(rule.content, str):
                try:
                    pattern_data = json.loads(rule.content)
                except Exception:
                    # Attempt to extract first JSON array
                    if "[" in rule.content and "]" in rule.content:
                        candidate = rule.content[
                            rule.content.index("[") : rule.content.rindex("]") + 1
                        ]
                        pattern_data = json.loads(candidate)
                    else:
                        return []
            else:
                pattern_data = rule.content

            if isinstance(pattern_data, list) and pattern_data:
                if isinstance(pattern_data[0], dict):
                    patterns = [pattern_data]
                else:
                    patterns = pattern_data
            else:
                return []

            use_dependency = self._is_dependency_pattern(pattern_data)
            if use_dependency:
                matcher = DependencyMatcher(self._nlp.vocab)
                matcher.add(rule.name, patterns)
            else:
                matcher = Matcher(self._nlp.vocab)
                matcher.add(rule.name, patterns)

            text = self._select_text(input_data, text_field)
            if self.use_spacy_ner:
                doc = self._nlp(text)
            elif "ner" in self._nlp.pipe_names:
                with self._nlp.disable_pipes("ner"):
                    doc = self._nlp(text)
            else:
                doc = self._nlp(text)

            # Build entity lookup (optional, uses spaCy NER)
            char_to_ent = {}
            if self.use_spacy_ner:
                for ent in doc.ents:
                    for i in range(ent.start_char, ent.end_char):
                        char_to_ent[i] = (ent.label_, ent.text)

            results = []
            matches = matcher(doc)
            for match in matches:
                if use_dependency:
                    _, token_ids = match
                    if not token_ids:
                        continue
                    start_tok = min(token_ids)
                    end_tok = max(token_ids) + 1
                else:
                    _, start_tok, end_tok = match

                span = doc[start_tok:end_tok]
                match_text = span.text
                start_char = span.start_char
                end_char = span.end_char

                ent_type = None
                ent_label = None
                if start_char in char_to_ent:
                    ent_type, ent_label = char_to_ent[start_char]

                token_spans = None
                if use_dependency:
                    token_spans = [
                        {
                            "text": doc[i].text,
                            "start": doc[i].idx,
                            "end": doc[i].idx + len(doc[i].text),
                        }
                        for i in sorted(token_ids)
                    ]
                else:
                    token_spans = [
                        {
                            "text": token.text,
                            "start": token.idx,
                            "end": token.idx + len(token.text),
                        }
                        for token in doc[start_tok:end_tok]
                    ]

                if rule.output_template:
                    templated = substitute_template(
                        rule.output_template,
                        match_text,
                        start_char,
                        end_char,
                        groups=(),
                        ent_type=ent_type,
                        ent_label=ent_label,
                        token_spans=token_spans,
                    )
                    results.append(templated)
                else:
                    results.append(
                        Span(
                            text=match_text,
                            start=start_char,
                            end=end_char,
                            score=rule.confidence,
                        )
                    )
            return results

        except ImportError:
            print("   ⚠ spaCy not installed. Run: pip install spacy")
            return []
        except Exception:
            return []

    def _select_text(self, input_data: dict, text_field: str | None) -> str:
        """Pick a string field for regex/spaCy matching."""
        if text_field:
            value = input_data.get(text_field)
            if isinstance(value, str):
                return value

        text_fields = [v for v in input_data.values() if isinstance(v, str)]
        return max(text_fields, key=len) if text_fields else ""

    def _rule_sort_key(self, rule: Rule) -> tuple:
        """Deterministic ordering: priority desc, then measured precision desc.

        Within the same priority, rules with higher validated precision
        (measured on held-out data by ranking.rank_rules) run first, so when
        two rules conflict the empirically more precise one wins. Rules
        without validated stats fall back to their confidence score.
        """
        precision = (
            rule.validated_precision if rule.validated_precision is not None else rule.confidence
        )
        name_key = rule.name.casefold() if rule.name else ""
        id_key = rule.id or ""
        return (-rule.priority, -precision, name_key, id_key)

    def _is_dependency_pattern(self, pattern_data: list) -> bool:
        """Detect spaCy DependencyMatcher patterns."""
        for item in pattern_data:
            if isinstance(item, dict) and (
                "RIGHT_ID" in item or "LEFT_ID" in item or "REL_OP" in item
            ):
                return True
        return False

    def _deduplicate_dicts(self, items: list[dict], overlap_threshold: float = 0.7) -> list[dict]:
        """Deduplicate a list of dicts based on text span overlap."""
        if not items:
            return []

        has_spans = all(
            isinstance(item, dict) and "start" in item and "end" in item for item in items
        )

        if not has_spans:
            seen = []
            for item in items:
                if item not in seen:
                    seen.append(item)
            return seen

        def _to_int(value, default=0):
            try:
                if isinstance(value, (int, float)):
                    return int(value)
                if isinstance(value, str):
                    return int(float(value))
            except Exception:
                return default
            return default

        unique = []
        for item in items:
            is_dup = False
            item_type = item.get("type") or item.get("label")
            item_start = _to_int(item.get("start", 0), default=0)
            item_end = _to_int(item.get("end", 0), default=0)

            for existing in unique:
                existing_type = existing.get("type") or existing.get("label")
                existing_start = _to_int(existing.get("start", 0), default=0)
                existing_end = _to_int(existing.get("end", 0), default=0)

                inter_start = max(item_start, existing_start)
                inter_end = min(item_end, existing_end)
                intersection = max(0, inter_end - inter_start)
                union = (item_end - item_start) + (existing_end - existing_start) - intersection
                iou = intersection / union if union > 0 else 0

                if iou > overlap_threshold and item_type == existing_type:
                    is_dup = True
                    break

            if not is_dup:
                unique.append(item)

        return unique

    def _resolve_overlaps(self, items: list[dict]) -> list[dict]:
        """Keep the longest match among overlapping spans.
        Resolves overlaps within the same type, or across types if cross_type_overlaps is True.
        """
        if not items:
            return items
        has_spans = all(
            isinstance(item, dict) and "start" in item and "end" in item for item in items
        )
        if not has_spans:
            return items

        def _to_int(value, default=0):
            try:
                if isinstance(value, (int, float)):
                    return int(value)
                if isinstance(value, str):
                    return int(float(value))
            except Exception:
                return default
            return default

        def _type(item):
            return item.get("type") or item.get("label")

        sorted_items = sorted(
            items,
            key=lambda x: _to_int(x.get("end", 0)) - _to_int(x.get("start", 0)),
            reverse=True,
        )

        accepted = []
        for item in sorted_items:
            item_start = _to_int(item.get("start", 0))
            item_end = _to_int(item.get("end", 0))

            overlaps = any(
                (self.cross_type_overlaps or _type(item) == _type(ex))
                and item_start < _to_int(ex.get("end", 0))
                and item_end > _to_int(ex.get("start", 0))
                for ex in accepted
            )

            if not overlaps:
                accepted.append(item)

        # Restore document order
        accepted.sort(key=lambda x: _to_int(x.get("start", 0)))
        return accepted

    def _normalize_label(self, results: Any) -> str | None:
        """Normalize classification output to a single label string."""
        if isinstance(results, str):
            return results.strip() or None
        if isinstance(results, Span):
            return results.text.strip() or None
        if isinstance(results, dict):
            for key in ("label", "type", "text"):
                value = results.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
            return None
        if isinstance(results, list) and results:
            return self._normalize_label(results[0])
        return None
