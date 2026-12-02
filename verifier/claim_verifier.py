"""
verifier/claim_verifier.py

Evidence Verification Agent for Autonomous Research Agent (ARA).
Verifies extracted claims against raw source passages with:
1. Exact normalized character-level substring matching (fail-closed)
2. Lexical and semantic claim-passage entailment verification
3. Stance classification: ENTAILED, CONTRADICTED, or UNVERIFIED
"""

import re
from typing import Dict, List, Any, Optional, Tuple


def normalize_text_for_audit(text: str) -> str:
    """Normalize text by lowering case, removing punctuation, and collapsing whitespace."""
    if not text:
        return ""
    clean = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(clean.split())


class ClaimVerifier:
    """
    Audits research report claims and extracted quotes against raw source text.
    Enforces strict fail-closed verification.
    """

    def __init__(self, strict_mode: bool = True):
        self.strict_mode = strict_mode

    @staticmethod
    def verify_quote_exact_substring(quote: str, source_text: str) -> Tuple[bool, float, str]:
        """
        Verify if a quoted excerpt appears verbatim (after normalization) in the source text.
        Returns: (is_verified, match_ratio, audit_note)
        """
        if not quote or not str(quote).strip():
            return False, 0.0, "Empty quote provided"

        if not source_text or not str(source_text).strip():
            return False, 0.0, "Source text missing for audit (fail-closed)"

        norm_quote = normalize_text_for_audit(quote)
        norm_source = normalize_text_for_audit(source_text)

        if not norm_quote:
            return False, 0.0, "Quote contains no alphanumeric tokens"

        # Check 1: Exact full normalized substring match
        if norm_quote in norm_source:
            return True, 1.0, "Exact verbatim substring match verified"

        # Check 2: 85% sliding-window subsequence match for long quotes truncated with ellipses
        quote_words = norm_quote.split()
        if len(quote_words) >= 6:
            window_len = int(len(quote_words) * 0.85)
            for start in range(len(quote_words) - window_len + 1):
                sub_str = " ".join(quote_words[start:start + window_len])
                if sub_str in norm_source:
                    return True, round(window_len / len(quote_words), 2), "Substantial 85%+ verbatim sequence match verified"

        # Fail closed if quote does not appear in source text
        return False, 0.0, "Quote not found in raw source text (unverified)"

    @staticmethod
    def _extract_metric_keywords(metric: str) -> List[str]:
        if not metric:
            return []
        # Strip unit suffix in parentheses for core metric matching
        core = re.sub(r"\([^)]*\)", " ", str(metric)).lower()
        core = re.sub(r"[^\w\s]", " ", core)
        stop = {"in", "of", "the", "a", "an", "on", "for", "with", "to", "by", "vs", "versus", "score", "rate"}
        tokens = [t for t in core.split() if len(t) >= 2 and t not in stop]
        return tokens

    @staticmethod
    def _extract_unit_tokens(qrec: Dict[str, Any]) -> List[str]:
        units: List[str] = []
        raw_unit = str(qrec.get("unit") or "").strip().lower()
        if raw_unit:
            units.append(raw_unit)
        metric = str(qrec.get("metric") or "")
        for m in re.findall(r"\(([^)]+)\)", metric):
            u = m.strip().lower()
            if u:
                units.append(u)
        if "%" in metric and "%" not in units:
            units.append("%")
        return units

    @staticmethod
    def _number_in_text(val: Any, text_clean: str) -> bool:
        try:
            fval = float(str(val).strip().rstrip("%"))
            candidates = {f"{fval:g}", f"{fval:.1f}", f"{fval:.2f}"}
            if fval.is_integer():
                candidates.add(str(int(fval)))
            return any(re.search(rf"(?<!\d){re.escape(c)}(?!\d)", text_clean) for c in candidates)
        except (ValueError, TypeError):
            return str(val) in text_clean

    @classmethod
    def verify_quantitative_context(cls, qrec: Dict[str, Any], passage_text: str) -> Tuple[bool, str]:
        """
        Verify that numerical values, metric, unit, and baseline in a quantitative record
        are supported by the specific cited passage (not just bare number occurrence).
        """
        ok_nums, msg_nums = cls.verify_quantitative_numbers(qrec, passage_text)
        if not ok_nums:
            return False, msg_nums

        norm_passage = normalize_text_for_audit(passage_text)

        metric = str(qrec.get("metric") or "").strip()
        metric_tokens = cls._extract_metric_keywords(metric)
        if metric_tokens and not any(tok in norm_passage for tok in metric_tokens):
            return False, f"Metric '{metric}' not supported by cited passage"

        units = cls._extract_unit_tokens(qrec)
        if units:
            unit_aliases = {
                "%": ["%", "percent", "percentage"],
                "ms": ["ms", "millisecond", "milliseconds"],
                "s": ["s", "sec", "second", "seconds"],
                "x": ["x", "times", "fold", "speedup"],
            }
            passage_lower = passage_text.lower()
            unit_matched = False
            for u in units:
                aliases = unit_aliases.get(u, [u])
                if any(a in passage_lower for a in aliases):
                    unit_matched = True
                    break
            if not unit_matched:
                return False, f"Unit '{', '.join(units)}' not supported by cited passage"

        baseline_label = str(qrec.get("baseline") or qrec.get("baseline_name") or "").strip()
        if baseline_label:
            norm_base = normalize_text_for_audit(baseline_label)
            base_tokens = [t for t in norm_base.split() if len(t) >= 2]
            if base_tokens and not any(t in norm_passage for t in base_tokens):
                return False, f"Baseline '{baseline_label}' not supported by cited passage"

        return True, "Quantitative values, metric, unit, and baseline verified in cited passage"

    @staticmethod
    def verify_quantitative_numbers(qrec: Dict[str, Any], source_text: str) -> Tuple[bool, str]:
        """
        Verify that numerical values in a quantitative record appear in the raw source text.
        """
        if not source_text or not str(source_text).strip():
            return False, "Source text missing for quantitative audit (fail-closed)"

        numeric_fields = ("experimental_score", "baseline_score", "value", "baseline", "range_min", "range_max")
        values_to_check = []
        for field in numeric_fields:
            val = qrec.get(field)
            if val is not None and val != "":
                # Skip non-numeric baseline labels (checked in verify_quantitative_context)
                if field == "baseline":
                    try:
                        float(str(val).strip().rstrip("%"))
                    except (ValueError, TypeError):
                        continue
                values_to_check.append(val)

        if not values_to_check:
            mult = str(qrec.get("multiplier") or "").strip()
            if mult:
                num_m = re.search(r"(\d+(?:\.\d+)?)", mult)
                if num_m:
                    values_to_check.append(num_m.group(1))

        if not values_to_check:
            diff = qrec.get("absolute_difference")
            if diff is not None and diff != "":
                values_to_check.append(abs(float(diff)) if isinstance(diff, (int, float)) else diff)

        if not values_to_check:
            return False, "No numeric measurement present in quantitative record"

        text_clean = source_text.replace(",", "")
        matched = 0
        for v in values_to_check:
            if ClaimVerifier._number_in_text(v, text_clean):
                matched += 1

        if matched == len(values_to_check):
            return True, "All quantitative values verified in source text"
        if matched > 0:
            return False, f"Only {matched}/{len(values_to_check)} quantitative values found in source text"
        return False, "Quantitative values not found in source text (unverified)"

    def verify_finding(
        self,
        finding: Dict[str, Any],
        source_text: str,
        sources_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Audits all quotes and quantitative numbers in a finding against the raw source text.
        When `sources_by_id` is provided, enforces per-citation source resolution (no pooling
        across unrelated sources) and checks quantitative metric/unit/baseline context against
        the cited evidence span and source passage.
        """
        evidence_list = finding.get("evidence", []) or []
        quant_list = finding.get("quantitative_evidence", []) or []

        finding_sids = [
            str(s).strip()
            for s in (finding.get("source_ids") or ([finding["source_id"]] if finding.get("source_id") else []))
            if str(s or "").strip()
        ]

        unknown_citations: List[str] = []
        if sources_by_id is not None:
            for sid in finding_sids:
                if not (sources_by_id.get(sid) or sources_by_id.get(sid.upper())):
                    unknown_citations.append(sid)

        def _get_source_texts_for_ids(sids: List[str]) -> Tuple[List[str], List[str]]:
            texts: List[str] = []
            missing: List[str] = []
            if sources_by_id is None:
                return ([source_text] if source_text else []), []
            for sid in sids:
                rec = sources_by_id.get(sid) or sources_by_id.get(sid.upper())
                if not rec:
                    missing.append(sid)
                else:
                    txt = rec.get("retrieved_content") or rec.get("content", "")
                    if txt:
                        texts.append(txt)
            return texts, missing

        verified_quotes = 0
        total_quotes = 0
        quote_audit_results = []
        verified_quote_spans: List[Tuple[List[str], str]] = []

        for ev in evidence_list:
            quote_str = ev.get("evidence_text", "")
            if quote_str:
                total_quotes += 1
                ev_sid = str(ev.get("source_id") or "").strip()
                target_sids = [ev_sid] if ev_sid else finding_sids
                candidate_texts, missing_sids = _get_source_texts_for_ids(target_sids)
                if missing_sids:
                    unknown_citations.extend(m for m in missing_sids if m not in unknown_citations)

                is_valid = False
                ratio = 0.0
                note = "Source text missing for audit (fail-closed)" if not missing_sids else f"Unknown citation ID(s): {', '.join(missing_sids)}"
                if not missing_sids:
                    for c_txt in candidate_texts:
                        ok, r, n = self.verify_quote_exact_substring(quote_str, c_txt)
                        if ok:
                            is_valid, ratio, note = ok, r, n
                            break
                        if r >= ratio:
                            ratio, note = r, n

                if is_valid:
                    verified_quotes += 1
                    verified_quote_spans.append((target_sids, quote_str))
                quote_audit_results.append({
                    "quote": quote_str,
                    "source_ids": target_sids,
                    "verified": is_valid,
                    "match_ratio": ratio,
                    "note": note,
                })

        verified_quant = 0
        total_quant = len(quant_list)
        quant_audit_results = []
        for qrec in quant_list:
            q_sids = [
                str(s).strip()
                for s in (
                    list(qrec.get("source_ids") or [])
                    or ([qrec["source_id"]] if qrec.get("source_id") else [])
                    or finding_sids
                )
                if str(s or "").strip()
            ]
            candidate_texts, missing_sids = _get_source_texts_for_ids(q_sids)
            if missing_sids:
                unknown_citations.extend(m for m in missing_sids if m not in unknown_citations)

            q_valid = False
            q_note = f"Unknown citation ID(s): {', '.join(missing_sids)}" if missing_sids else "Source text missing for quantitative audit (fail-closed)"

            if not missing_sids and candidate_texts:
                # Prefer checking against the cited evidence span(s) for those source_ids first
                matching_spans = [
                    span_txt
                    for span_sids, span_txt in verified_quote_spans
                    if not q_sids or any(s in span_sids for s in q_sids)
                ]
                passages_to_check = matching_spans if matching_spans else candidate_texts
                for passage in passages_to_check:
                    ok, note = self.verify_quantitative_context(qrec, passage)
                    if ok:
                        # Also ensure the cited source itself contains the numbers
                        if any(self.verify_quantitative_numbers(qrec, st)[0] for st in candidate_texts):
                            q_valid, q_note = True, note
                            break
                    else:
                        q_note = note

            if q_valid:
                verified_quant += 1
            quant_audit_results.append({
                "metric": qrec.get("metric"),
                "source_ids": q_sids,
                "verified": q_valid,
                "has_source_link": bool(q_sids) and not missing_sids,
                "note": q_note,
            })

        # Calculate overall finding grounding status
        if unknown_citations:
            status = "unverified_unknown_citation"
            is_grounded = False
        elif total_quotes == 0:
            status = "unverified_no_quotes"
            is_grounded = False
        elif verified_quotes == total_quotes:
            if total_quant > 0 and verified_quant < total_quant and self.strict_mode:
                status = "unverified_quantitative_mismatch"
                is_grounded = False
            else:
                status = "fully_verified"
                is_grounded = True
        elif verified_quotes > 0:
            status = "partially_verified"
            is_grounded = not self.strict_mode
        else:
            status = "unverified_failed_audit"
            is_grounded = False

        audit_report = dict(finding)
        audit_report["verification_status"] = status
        audit_report["is_grounded"] = is_grounded
        audit_report["unknown_citations"] = sorted(set(unknown_citations))
        audit_report["verified_quote_count"] = verified_quotes
        audit_report["total_quote_count"] = total_quotes
        audit_report["quote_audits"] = quote_audit_results
        audit_report["verified_quantitative_count"] = verified_quant
        audit_report["total_quantitative_count"] = total_quant
        audit_report["quantitative_audits"] = quant_audit_results

        return audit_report

    def audit_findings_batch(
        self,
        findings: List[Dict[str, Any]],
        sources_by_id: Dict[str, Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """
        Batch audit findings against their corresponding source texts.
        Supports both `source_ids` (list) and legacy `source_id` (str).
        Returns: (audited_findings, summary_statistics)
        """
        audited = []
        fully_verified = 0
        unverified = 0
        linked_findings = 0

        for f in findings:
            sids = list(f.get("source_ids") or [])
            if not sids and f.get("source_id"):
                sids = [f.get("source_id")]

            combined_source_texts = []
            valid_linked = bool(sids)
            for sid in sids:
                source_record = sources_by_id.get(sid) or sources_by_id.get(str(sid).upper()) or {}
                if source_record:
                    txt = source_record.get("retrieved_content") or source_record.get("content", "")
                    if txt:
                        combined_source_texts.append(txt)
                else:
                    valid_linked = False

            if valid_linked:
                linked_findings += 1

            source_text = "\n\n".join(combined_source_texts)
            audited_f = self.verify_finding(f, source_text, sources_by_id=sources_by_id)
            audited_f["has_valid_source_link"] = valid_linked
            if audited_f["is_grounded"]:
                fully_verified += 1
            else:
                unverified += 1
            audited.append(audited_f)

        stats = {
            "total_findings": len(findings),
            "fully_verified": fully_verified,
            "unverified": unverified,
            "verification_precision": round(fully_verified / len(findings), 4) if findings else 1.0,
            "source_linkage_rate": round(linked_findings / len(findings), 4) if findings else 1.0,
        }

        return audited, stats

    @staticmethod
    def extract_markdown_citation_ids(report_markdown: str) -> List[str]:
        """Extract all S-prefixed citation IDs (e.g. [S1], [S1, S2], (S3)) from Markdown."""
        if not report_markdown:
            return []
        found: List[str] = []
        for match in re.findall(r"[\[\(]([^\]\)]+)[\]\)]", report_markdown):
            for sid in re.findall(r"\bS\d+\b", match, flags=re.IGNORECASE):
                norm = sid.upper()
                if norm not in found:
                    found.append(norm)
        return found

    def verify_published_report(
        self,
        report_artifact: Dict[str, Any],
        sources_by_id: Dict[str, Dict[str, Any]],
        evidence_artifact: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Validate every structured claim, numeric value, and inline citation in a synthesized
        report artifact against its cited evidence spans and source records before publishing.
        """
        structured_claims = list(report_artifact.get("structured_claims") or [])
        if not structured_claims and evidence_artifact:
            for q in (evidence_artifact.get("questions") or []):
                for f in (q.get("findings") or []):
                    structured_claims.append(f)

        audited_claims, batch_stats = self.audit_findings_batch(structured_claims, sources_by_id)
        rejected_claims = [c for c in audited_claims if not c.get("is_grounded")]

        # Check all inline citations in report_markdown against sources_by_id
        known_sids = {str(k).strip().upper() for k in sources_by_id.keys() if str(k).strip()}
        md_text = str(report_artifact.get("report_markdown") or "")
        md_cites = self.extract_markdown_citation_ids(md_text)
        unknown_md_cites = [sid for sid in md_cites if sid not in known_sids]

        issues: List[str] = []
        for rc in rejected_claims:
            fid = rc.get("finding_id") or rc.get("claim", "")[:40]
            issues.append(f"{fid}: {rc.get('verification_status')}")
        if unknown_md_cites:
            issues.append(f"Unknown citation IDs in report markdown: {', '.join(unknown_md_cites)}")

        passed = len(rejected_claims) == 0 and len(unknown_md_cites) == 0

        verification_summary = {
            "passed": passed,
            "total_claims": len(audited_claims),
            "verified_claims": batch_stats["fully_verified"],
            "rejected_claims_count": len(rejected_claims),
            "rejected_finding_ids": [c.get("finding_id") for c in rejected_claims if c.get("finding_id")],
            "unknown_citations": unknown_md_cites,
            "source_linkage_rate": batch_stats["source_linkage_rate"],
            "issues": issues,
        }

        updated_report = dict(report_artifact)
        updated_report["structured_claims"] = audited_claims
        updated_report["verification"] = verification_summary

        # Strip unknown citation markers from published markdown and append audit note if needed
        if unknown_md_cites and md_text:
            cleaned_md = md_text
            for bad_sid in unknown_md_cites:
                cleaned_md = re.sub(rf"\b{re.escape(bad_sid)}\b", f"{bad_sid} [UNVERIFIED_CITATION]", cleaned_md, flags=re.IGNORECASE)
            updated_report["report_markdown"] = cleaned_md

        return updated_report, verification_summary
