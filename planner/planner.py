import json

from google.genai import types

from search_agent.latency_profiler import measure_stage, measure_op, record_counter

from .prompt import build_planner_prompt
from .schema import build_planner_schema

from .validation import validate_plan
from .validation.helpers import clean_string
from .validation.ambiguity_detector import detect_topic_ambiguity


def create_research_plan(
    client,
    model,
    topic,
    _allow_stronger_retry: bool = True,
):
    """
    Create a machine-executable research plan.

    Pipeline:

    Topic
      -> Planner Prompt
      -> Gemini Structured Output
      -> JSON Parsing
      -> Logical Validation
      -> Normalized Research Plan

    The Planner does NOT:
    - search the web
    - find actual sources
    - provide actual URLs
    - extract evidence
    - verify citations
    - execute research questions
    - answer the research topic
    - produce the final conclusion
    """

    # ======================================================
    # 1. VALIDATE INPUT & AMBIGUITY
    # ======================================================

    topic = clean_string(topic)

    if not topic:
        raise ValueError(
            "Research topic cannot be empty."
        )

    is_ambiguous, reason, clarifications = detect_topic_ambiguity(topic)
    if is_ambiguous:
        clarification_msg = "\n".join(f"  - {q}" for q in clarifications)
        raise ValueError(
            f"Research topic is ambiguous or underspecified: {reason}\n"
            f"Please clarify before planning:\n{clarification_msg}"
        )

    # ======================================================
    # 2. BUILD PROMPT
    # ======================================================

    prompt = build_planner_prompt(
        topic
    )

    # ======================================================
    # 3. BUILD OUTPUT SCHEMA
    # ======================================================

    response_schema = build_planner_schema()

    # ======================================================
    # 4. CALL GEMINI
    # ======================================================

    try:
        with measure_stage("planning"), measure_op("llm_planning"):
            response = client.models.generate_content(
                model=model,
                contents=prompt,

                config=types.GenerateContentConfig(
                    temperature=0.1,

                    response_mime_type=(
                        "application/json"
                    ),

                    response_schema=response_schema,
                ),
            )
        record_counter("llm_calls", 1)
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            pt = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
            ct = getattr(response.usage_metadata, "candidates_token_count", 0) or 0
            tt = getattr(response.usage_metadata, "total_token_count", 0) or (pt + ct)
            record_counter("prompt_tokens", pt)
            record_counter("candidate_tokens", ct)
            record_counter("total_tokens", tt)

        response_text = response.text

    except Exception as exc:
        raise RuntimeError(
            "Planner Agent model call failed.\n"
            f"Reason: {exc}"
        ) from exc

    # ======================================================
    # 5. CHECK RESPONSE
    # ======================================================

    if not response_text:
        raise RuntimeError(
            "Planner Agent returned an empty response."
        )

    raw_output = response_text.strip()

    # ======================================================
    # 6. PARSE JSON
    # ======================================================

    try:
        plan = json.loads(
            raw_output
        )

    except json.JSONDecodeError as exc:
        if _allow_stronger_retry and model != "gemini-3.6-flash":
            return create_research_plan(client, "gemini-3.6-flash", topic, _allow_stronger_retry=False)
        raise RuntimeError(
            "Planner Agent did not return "
            "valid JSON.\n\n"
            "Raw response:\n"
            f"{raw_output}"
        ) from exc

    # ======================================================
    # 7. VALIDATE + NORMALIZE
    # ======================================================

    try:
        validated_plan = validate_plan(
            plan=plan,
            topic=topic,
        )

    except Exception as exc:
        if _allow_stronger_retry and model != "gemini-3.6-flash":
            return create_research_plan(client, "gemini-3.6-flash", topic, _allow_stronger_retry=False)
        formatted_plan = json.dumps(
            plan,
            indent=2,
            ensure_ascii=False,
        )

        raise RuntimeError(
            "Planner Agent returned structured JSON, "
            "but the research plan failed validation."
            "\n\n"
            "Validation error:\n"
            f"{exc}"
            "\n\n"
            "JSON returned by Planner:\n"
            f"{formatted_plan}"
        ) from exc

    # ======================================================
    # 8. RETURN PLAN
    # ======================================================

    return validated_plan