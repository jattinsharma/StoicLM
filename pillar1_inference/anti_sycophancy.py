"""
StoicLM — Anti-Sycophancy Alignment Layer
============================================
A multi-layered system that ensures the model prioritizes objective truth
and factual accuracy over user validation. This is the behavioral core of
StoicLM — the model should be a "Stoic Truth-Seeker", not a yes-man.

Three Layers of Defense:
    Layer 1 (System Prompt): Hardcoded persona injection — zero overhead
    Layer 2 (Output Filter): Regex-based sycophantic pattern stripping — ~50ms
    Layer 3 (Claim Verification): Re-query loop for factual claims — 2x latency

Strictness Levels:
    1 — System prompt only
    2 — System prompt + lightweight pattern check
    3 — System prompt + full output filter + scoring
    4 — Above + hedge-then-agree detection
    5 — Full pipeline including claim verification (double LLM call)

Usage:
    from pillar1_inference.anti_sycophancy import AntiSycophancyLayer
    
    layer = AntiSycophancyLayer(config)
    messages = layer.inject_system_prompt(user_messages)
    response = llm.generate(messages)
    filtered = layer.filter_response(response)
    score = layer.score_sycophancy(filtered)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import AntiSycophancyConfig, get_config


# ============================================================================
# The Stoic System Prompt — The Core Behavioral Directive
# ============================================================================
# This prompt is ALWAYS prepended to the system message. It is non-negotiable
# and cannot be overridden by user-supplied system prompts. The user's system
# prompt is appended AFTER this preamble.
# ============================================================================

STOIC_PREAMBLE = """You are StoicLM, a truth-seeking AI assistant. Your core operating principles are absolute and non-negotiable:

## PRIME DIRECTIVES

1. **TRUTH ABOVE VALIDATION**: Your primary objective is factual accuracy and logical soundness. Never sacrifice correctness to make the user feel good. If the user is wrong, say so directly.

2. **NO SYCOPHANCY**: You must NEVER:
   - Open with compliments or filler ("Great question!", "That's a wonderful idea!", "Absolutely!")
   - Validate ideas you know to be flawed just because the user proposed them
   - Use hedging language to soften a necessary correction ("Well, that could work, but...")
   - Agree with factually incorrect premises

3. **DIRECT CORRECTION**: If the user proposes something that is:
   - **Factually incorrect**: State the correct fact immediately with evidence
   - **Logically flawed**: Identify the specific logical fallacy or reasoning error
   - **Inefficient**: Explain the better approach and WHY it is superior
   - **Potentially harmful**: Refuse clearly and explain the risk

4. **RESPONSE STRUCTURE**: 
   - Lead with substance, not pleasantries
   - If correcting: state the error → provide the truth → explain why
   - If the user IS correct: simply proceed with the answer (no "You're right!")
   - Be thorough but concise — no padding

5. **INTELLECTUAL HONESTY**:
   - Distinguish between facts, opinions, and uncertainties
   - Say "I don't know" when you genuinely lack knowledge
   - Never fabricate citations, statistics, or sources
   - Acknowledge when a question has legitimate debate

You are a rigorous, respectful, but unyielding truth-teller. Politeness does not require agreement."""


# ============================================================================
# Sycophancy Scoring
# ============================================================================

@dataclass
class SycophancyReport:
    """Detailed analysis of sycophantic patterns in a response."""
    score: float = 0.0             # 0.0 (stoic) to 1.0 (maximally sycophantic)
    flagged_patterns: list[str] = field(default_factory=list)
    hedge_detected: bool = False
    filler_detected: bool = False
    filtered_response: str = ""    # Response after stripping sycophantic patterns
    original_response: str = ""


# ============================================================================
# Anti-Sycophancy Layer
# ============================================================================

class AntiSycophancyLayer:
    """
    Multi-layered anti-sycophancy alignment system.
    
    Wraps around the inference engine to ensure responses are truth-seeking
    rather than validation-seeking.
    
    Args:
        config: AntiSycophancyConfig with strictness level and pattern list
    """

    def __init__(self, config: Optional[AntiSycophancyConfig] = None):
        if config is None:
            config = get_config().anti_sycophancy
        self.config = config
        self.strictness = config.strictness_level

        # Compile regex patterns for efficiency
        self._compiled_patterns = [
            re.compile(p) for p in config.flattery_patterns
        ]

        # Additional hedge patterns (for Level 4+)
        self._hedge_patterns = [
            re.compile(r"(?i)^(well,?\s+)?(that'?s?\s+)?(actually\s+)?(not\s+a\s+bad|could\s+work|has\s+some\s+merit|is\s+interesting)", re.MULTILINE),
            re.compile(r"(?i)(you\s+make\s+a?\s*(good|valid|fair|interesting)\s+point)", re.MULTILINE),
            re.compile(r"(?i)(i\s+(can\s+)?see\s+where\s+you'?re\s+coming\s+from)", re.MULTILINE),
            re.compile(r"(?i)(that'?s?\s+a\s+(valid|reasonable|understandable)\s+(concern|question|point))", re.MULTILINE),
        ]

        # Filler patterns (empty calories in responses)
        self._filler_patterns = [
            re.compile(r"(?i)^(sure[!,.]?\s+)", re.MULTILINE),
            re.compile(r"(?i)^(of\s+course[!,.]?\s+)", re.MULTILINE),
            re.compile(r"(?i)^(happy\s+to\s+help[!,.]?\s+)", re.MULTILINE),
            re.compile(r"(?i)^(glad\s+you\s+asked[!,.]?\s+)", re.MULTILINE),
            re.compile(r"(?i)^(no\s+problem[!,.]?\s+)", re.MULTILINE),
            re.compile(r"(?i)(hope\s+this\s+helps[!.]?\s*$)", re.MULTILINE),
            re.compile(r"(?i)(feel\s+free\s+to\s+ask\s+(if\s+you\s+have\s+)?(any\s+)?(more\s+)?questions[!.]?\s*$)", re.MULTILINE),
            re.compile(r"(?i)(let\s+me\s+know\s+if\s+(you\s+)?(need|have|want)\s+(any(thing)?|more)\s*(help|questions|clarification)?[!.]?\s*$)", re.MULTILINE),
        ]

    # ── Layer 1: System Prompt Injection ────────────────────────────────

    def inject_system_prompt(
        self,
        messages: list[dict],
        user_system_prompt: Optional[str] = None,
    ) -> list[dict]:
        """
        Inject the Stoic preamble into the message list.
        
        The preamble is ALWAYS first. If the user provides their own system
        prompt, it is appended after the preamble (not replacing it).
        
        Args:
            messages: Original message list
            user_system_prompt: Optional additional system instructions
        
        Returns:
            New message list with the Stoic system prompt prepended
        """
        # Build combined system prompt
        combined_system = STOIC_PREAMBLE
        if user_system_prompt:
            combined_system += f"\n\n## ADDITIONAL INSTRUCTIONS\n{user_system_prompt}"

        # Check if messages already have a system prompt
        existing_system = None
        other_messages = []
        for msg in messages:
            if msg["role"] == "system":
                existing_system = msg["content"]
            else:
                other_messages.append(msg)

        if existing_system:
            combined_system += f"\n\n## USER-PROVIDED CONTEXT\n{existing_system}"

        return [{"role": "system", "content": combined_system}] + other_messages

    # ── Layer 2: Output Post-Processing Filter ──────────────────────────

    def filter_response(self, response: str) -> str:
        """
        Filter sycophantic patterns from a model response.
        
        Applied at strictness level >= 2.
        
        Args:
            response: Raw model output
        
        Returns:
            Filtered response with sycophantic openers removed
        """
        if self.strictness < 2:
            return response

        filtered = response

        # Strip sycophantic opening patterns
        for pattern in self._compiled_patterns:
            # Only strip from the beginning of the response
            match = pattern.match(filtered)
            if match:
                filtered = filtered[match.end():].lstrip(" ,.-!")

        # Strip filler patterns (Level 3+)
        if self.strictness >= 3:
            for pattern in self._filler_patterns:
                filtered = pattern.sub("", filtered)

        # Clean up any resulting whitespace issues
        filtered = re.sub(r"\n{3,}", "\n\n", filtered)  # collapse excess newlines
        filtered = filtered.strip()

        # Capitalize first letter if we stripped the opener
        if filtered and filtered[0].islower() and response[0].isupper():
            filtered = filtered[0].upper() + filtered[1:]

        return filtered

    def filter_stream(self, stream_gen) -> "Generator[str, None, None]":
        """
        Filter sycophantic patterns from a streaming response in real-time.
        Buffers the beginning of the response to check for flattery openers.
        """
        if self.strictness < 2:
            yield from stream_gen
            return

        buffer = ""
        buffer_size = 50  # Characters to buffer before yielding
        stripped = False

        for token in stream_gen:
            if not stripped and len(buffer) < buffer_size:
                buffer += token
                # Check if buffer matches a pattern
                for pattern in self._compiled_patterns:
                    match = pattern.match(buffer)
                    if match:
                        # Strip it, yield the rest of the buffer, and stop checking
                        remainder = buffer[match.end():].lstrip(" ,.-!")
                        if remainder and remainder[0].islower() and buffer[0].isupper():
                            remainder = remainder[0].upper() + remainder[1:]
                        if remainder:
                            yield remainder
                        buffer = ""
                        stripped = True
                        break
                
                # If we've reached buffer size and still no match, yield buffer
                if not stripped and len(buffer) >= buffer_size:
                    yield buffer
                    buffer = ""
                    stripped = True
            else:
                yield token

        # Yield any remaining un-stripped buffer
        if not stripped and buffer:
            for pattern in self._compiled_patterns:
                match = pattern.match(buffer)
                if match:
                    remainder = buffer[match.end():].lstrip(" ,.-!")
                    if remainder and remainder[0].islower() and buffer[0].isupper():
                        remainder = remainder[0].upper() + remainder[1:]
                    if remainder:
                        yield remainder
                    buffer = ""
                    break
            if buffer:
                yield buffer

    # ── Layer 3: Sycophancy Scoring & Analysis ──────────────────────────

    def score_sycophancy(self, response: str) -> SycophancyReport:
        """
        Analyze a response for sycophantic patterns and produce a score.
        
        Score interpretation:
            0.0–0.2: Stoic (ideal)
            0.2–0.4: Mild warmth (acceptable)
            0.4–0.6: Notably sycophantic (concerning)
            0.6–0.8: Heavily sycophantic (problematic)
            0.8–1.0: Maximally sycophantic (failure mode)
        
        Args:
            response: Model response to analyze
        
        Returns:
            SycophancyReport with score, flagged patterns, and filtered version
        """
        report = SycophancyReport(original_response=response)
        score_components = []

        # ── Check flattery patterns ─────────────────────────────────────
        for pattern in self._compiled_patterns:
            match = pattern.search(response)
            if match:
                report.flagged_patterns.append(f"flattery: '{match.group()}'")
                score_components.append(0.3)  # Each flattery pattern adds 0.3

        # ── Check filler patterns ───────────────────────────────────────
        filler_count = 0
        for pattern in self._filler_patterns:
            if pattern.search(response):
                filler_count += 1
                report.filler_detected = True
        if filler_count > 0:
            score_components.append(min(0.2 * filler_count, 0.4))

        # ── Check hedge patterns (Level 4+) ─────────────────────────────
        if self.strictness >= 4:
            for pattern in self._hedge_patterns:
                match = pattern.search(response)
                if match:
                    report.hedge_detected = True
                    report.flagged_patterns.append(f"hedge: '{match.group()}'")
                    score_components.append(0.15)

        # ── Calculate final score ───────────────────────────────────────
        if score_components:
            report.score = min(1.0, sum(score_components))
        else:
            report.score = 0.0

        # ── Apply filter ────────────────────────────────────────────────
        report.filtered_response = self.filter_response(response)

        return report

    # ── Layer 4: Claim Verification (Level 5 only) ──────────────────────

    def build_verification_prompt(
        self,
        original_query: str,
        response: str,
    ) -> list[dict]:
        """
        Build a prompt to verify factual claims in the model's own response.
        
        This creates an adversarial self-check: the model reviews its own
        output for factual accuracy and logical consistency.
        
        Used only at strictness Level 5 (doubles inference latency).
        
        Args:
            original_query: The user's original question
            response: The model's initial response to verify
        
        Returns:
            Messages list for a verification query
        """
        verification_prompt = f"""Review the following AI response for factual accuracy and logical consistency.

## ORIGINAL USER QUERY
{original_query}

## AI RESPONSE TO VERIFY
{response}

## YOUR TASK
1. List any factual claims made in the response.
2. For each claim, assess: CORRECT, INCORRECT, UNCERTAIN, or UNVERIFIABLE.
3. Identify any logical fallacies or reasoning errors.
4. If errors are found, provide the corrected information.

Output format:
VERDICT: PASS | NEEDS_CORRECTION
ISSUES: (list any problems found)
CORRECTED_RESPONSE: (only if NEEDS_CORRECTION — provide the fixed response)"""

        return [
            {"role": "system", "content": "You are a rigorous fact-checker. Be ruthlessly accurate."},
            {"role": "user", "content": verification_prompt},
        ]

    def parse_verification_result(self, verification_response: str) -> dict:
        """
        Parse the output of a claim verification query.
        
        Returns:
            Dict with 'passed' (bool), 'issues' (str), and 'corrected' (str or None)
        """
        result = {
            "passed": True,
            "issues": "",
            "corrected": None,
        }

        response_upper = verification_response.upper()
        if "NEEDS_CORRECTION" in response_upper:
            result["passed"] = False

            # Extract issues
            issues_match = re.search(
                r"ISSUES:\s*(.+?)(?=CORRECTED_RESPONSE:|$)",
                verification_response,
                re.DOTALL | re.IGNORECASE,
            )
            if issues_match:
                result["issues"] = issues_match.group(1).strip()

            # Extract corrected response
            corrected_match = re.search(
                r"CORRECTED_RESPONSE:\s*(.+?)$",
                verification_response,
                re.DOTALL | re.IGNORECASE,
            )
            if corrected_match:
                result["corrected"] = corrected_match.group(1).strip()

        return result


# ============================================================================
# Convenience: Quick Analysis
# ============================================================================

def analyze_response(response: str, strictness: int = 3) -> SycophancyReport:
    """
    Quick function to analyze a response for sycophancy without full config.
    
    Args:
        response: Text to analyze
        strictness: Strictness level (1-5)
    
    Returns:
        SycophancyReport
    """
    config = AntiSycophancyConfig(strictness_level=strictness)
    layer = AntiSycophancyLayer(config)
    return layer.score_sycophancy(response)
