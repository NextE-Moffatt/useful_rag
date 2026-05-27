#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于问题的知识库问答系统
该系统首先根据问题选择相关文件，然后提取文件内容并使用大模型回答问题
"""

import os
import sys
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Iterable
import pandas as pd
import pdfplumber

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from llm.llm_client import LLMCaller


SUPPORTED_RETRIEVAL_EXTENSIONS = {
    ".md",
    ".txt",
    ".log",
    ".csv",
    ".json",
    ".pdf",
    ".xlsx",
    ".xls",
}

CHINESE_STOPWORDS = {
    "这个",
    "那个",
    "文档",
    "里面",
    "中的",
    "请问",
    "请帮",
    "帮我",
    "一下",
    "多少",
    "什么",
    "哪些",
    "如何",
    "怎么",
    "是否",
    "有没有",
}

@dataclass
class RetrievalCandidate:
    file_path: str
    score: int
    reason: str


@dataclass
class RetrievedSnippet:
    file_path: str
    content: str
    score: int
    location: str
    keywords: List[str]


class ProgressiveRetriever:
    """Progressively narrows files and reads local context snippets."""

    MAX_ROUNDS = 5
    MAX_CANDIDATES = 8
    MAX_SNIPPETS_TOTAL = 8
    MAX_SNIPPETS_PER_FILE = 3
    TEXT_CONTEXT_BEFORE = 6
    TEXT_CONTEXT_AFTER = 18
    FOCUS_CONTEXT_BEFORE = 40
    FOCUS_CONTEXT_AFTER = 24
    MAX_SNIPPET_CHARS = 3000
    MAX_EXCEL_ROWS = 200

    def __init__(self, knowledge_path: str):
        self.knowledge_path = Path(knowledge_path)

    def retrieve(self, question: str) -> List[RetrievedSnippet]:
        keywords = self._extract_keywords(question)
        focus_keywords = self._extract_focus_keywords(question)
        subject_keywords = self._extract_subject_keywords(question, focus_keywords)
        candidates = self._discover_candidates(keywords, subject_keywords)
        snippets: List[RetrievedSnippet] = []
        searched_files = set()

        for _ in range(self.MAX_ROUNDS):
            candidate = self._next_candidate(candidates, searched_files)
            if candidate is None:
                break

            searched_files.add(candidate.file_path)
            file_snippets = self._retrieve_from_file(
                candidate.file_path, keywords, focus_keywords
            )
            snippets.extend(file_snippets)

            if len(snippets) >= self.MAX_SNIPPETS_TOTAL:
                break
            if self._has_sufficient_context(file_snippets):
                break

        if not snippets:
            snippets = self._fallback_previews(candidates)

        return snippets[: self.MAX_SNIPPETS_TOTAL]

    def _extract_keywords(self, question: str) -> List[str]:
        tokens: List[str] = []

        patterns = [
            r"[A-Za-z][A-Za-z0-9_-]*",
            r"\d+(?:\.\d+)?",
            r"[\u4e00-\u9fff]{2,}",
        ]

        for pattern in patterns:
            tokens.extend(re.findall(pattern, question))

        for phrase in re.split(r"[\s,，。！？?;；:：()（）\[\]【】\"'`]+", question):
            phrase = phrase.strip()
            if len(phrase) >= 2:
                tokens.append(phrase)

        expanded: List[str] = []
        for token in tokens:
            normalized = token.strip().lower()
            if not normalized or normalized in CHINESE_STOPWORDS:
                continue
            expanded.append(normalized)

            if re.fullmatch(r"[\u4e00-\u9fff]{5,}", normalized):
                expanded.extend(self._chinese_ngrams(normalized))

        deduped: List[str] = []
        seen = set()
        for token in expanded:
            if token not in seen:
                seen.add(token)
                deduped.append(token)

        return deduped[:240]

    def _extract_focus_keywords(self, question: str) -> List[str]:
        normalized = re.sub(r"[\s,，。！？?;；:：()（）\[\]【】\"'`]+", "", question).lower()
        if not normalized:
            return []

        stem = normalized
        for suffix in sorted(
            ["是多少", "是什么", "有哪些", "有多少", "为多少", "多少", "什么", "吗"],
            key=len,
            reverse=True,
        ):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break

        candidates: List[str] = []
        if "的" in stem:
            tail = stem.rsplit("的", 1)[1]
            tail = re.sub(r"^(是|为|需要|需|有)", "", tail)
            candidates.append(tail)
        else:
            candidates.extend(self._tail_focus_candidates(stem))

        for match in re.finditer(
            r"(?:什么|哪些|多少)([\u4e00-\u9fffA-Za-z0-9_-]{2,})",
            normalized,
        ):
            candidates.append(match.group(1))

        if not candidates:
            candidates.append(stem)

        focus_keywords: List[str] = []
        seen = set()
        for candidate in candidates:
            candidate = candidate.strip()
            if not self._is_focus_keyword(candidate):
                continue
            if candidate not in seen:
                seen.add(candidate)
                focus_keywords.append(candidate)

        return focus_keywords

    def _extract_subject_keywords(
        self, question: str, focus_keywords: List[str]
    ) -> List[str]:
        normalized = re.sub(r"[\s,，。！？?;；:：()（）\[\]【】\"'`]+", "", question).lower()
        if not normalized:
            return []

        stem = normalized
        for suffix in sorted(
            ["是多少", "是什么", "有哪些", "有多少", "为多少", "多少", "什么", "吗"],
            key=len,
            reverse=True,
        ):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break

        if "的" in stem:
            subject_text = stem.rsplit("的", 1)[0]
        else:
            subject_text = stem
            for focus_keyword in sorted(focus_keywords, key=len, reverse=True):
                if subject_text.endswith(focus_keyword):
                    subject_text = subject_text[: -len(focus_keyword)]
                    break

        for focus_keyword in focus_keywords:
            subject_text = subject_text.replace(focus_keyword, "")

        subject_text = re.sub(r"^(请问|请帮|帮我)", "", subject_text)
        subject_text = self._remove_temporal_qualifiers(subject_text)
        return self._subject_anchor_candidates(subject_text)

    def _remove_temporal_qualifiers(self, text: str) -> str:
        text = re.sub(r"\d{4}年(?:第?[一二三四1234]季度|上半年|下半年|半年度|年度|年报)?", "", text)
        text = re.sub(r"第?[一二三四1234]季度", "", text)
        text = re.sub(r"\d{1,2}月(?:\d{1,2}日)?", "", text)
        return text

    def _subject_anchor_candidates(self, text: str) -> List[str]:
        candidates: List[str] = []
        for segment in re.findall(r"[a-z0-9_-]+|[\u4e00-\u9fff]+", text):
            if segment.isdigit():
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]+", segment):
                candidates.extend(
                    segment[start : start + width]
                    for width in range(min(8, len(segment)), 1, -1)
                    for start in range(0, len(segment) - width + 1)
                    if self._is_subject_anchor(segment[start : start + width])
                )
            elif self._is_subject_anchor(segment):
                candidates.append(segment)

        deduped: List[str] = []
        seen = set()
        for candidate in sorted(candidates, key=lambda item: (-len(item), item)):
            if any(candidate in existing for existing in deduped):
                continue
            if candidate not in seen:
                seen.add(candidate)
                deduped.append(candidate)
        return deduped[:12]

    def _is_subject_anchor(self, keyword: str) -> bool:
        if not keyword or keyword in CHINESE_STOPWORDS:
            return False
        if len(keyword) < 3:
            return False
        if re.fullmatch(r"\d+", keyword):
            return False
        if re.search(r"(年|季|季度|报告|收入|利润|多少|什么|哪些|如何|怎么)", keyword):
            return False
        return True

    def _tail_focus_candidates(self, text: str) -> List[str]:
        if len(text) < 2:
            return []
        max_width = min(8, len(text))
        return [text[-width:] for width in range(max_width, 1, -1)]

    def _is_focus_keyword(self, keyword: str) -> bool:
        if not keyword or keyword in CHINESE_STOPWORDS:
            return False
        if re.search(r"(什么|多少|哪些|如何|怎么|是否|有没有)", keyword):
            return False
        return 2 <= len(keyword) <= 20

    def _chinese_ngrams(self, text: str) -> List[str]:
        terms: List[str] = []
        max_width = min(10, len(text))
        for width in range(max_width, 1, -1):
            terms.extend(
                text[start : start + width]
                for start in range(0, len(text) - width + 1)
            )
        return terms

    def _discover_candidates(
        self, keywords: List[str], subject_keywords: List[str] | None = None
    ) -> List[RetrievalCandidate]:
        subject_keywords = subject_keywords or []
        index_scores = self._score_index_entries(subject_keywords or keywords)
        candidates: Dict[str, RetrievalCandidate] = {}

        for file_path in self._iter_supported_files():
            path_key = str(file_path)
            relative_path = self._safe_relative(file_path).lower()
            stem = file_path.stem.lower()
            score = index_scores.get(path_key, 0)
            reasons = []

            if score:
                reasons.append("index")

            path_hit_source = subject_keywords or keywords
            path_hits = self._dedupe_contained_keywords(
                [kw for kw in path_hit_source if kw in relative_path]
            )
            if path_hits:
                multiplier = 20 if subject_keywords else 4
                score += sum(
                    max(self._keyword_weight(keyword), len(keyword)) * multiplier
                    for keyword in path_hits
                )
                reasons.append("path")

            if self._question_mentions_filename(stem, keywords):
                score += 80
                reasons.append("filename")

            if file_path.suffix.lower() in {".md", ".txt", ".log", ".csv", ".json"}:
                content_hits = self._count_text_hits(file_path, keywords)
                if content_hits:
                    score += min(content_hits, 8)
                    reasons.append("content")

            if score > 0:
                candidates[path_key] = RetrievalCandidate(
                    file_path=path_key,
                    score=score,
                    reason="+".join(reasons),
                )

        if not candidates:
            for file_path in self._iter_supported_files():
                path_key = str(file_path)
                candidates[path_key] = RetrievalCandidate(
                    file_path=path_key,
                    score=1,
                    reason="fallback",
                )

        return sorted(candidates.values(), key=lambda item: item.score, reverse=True)[
            : self.MAX_CANDIDATES
        ]

    def _question_mentions_filename(self, stem: str, keywords: List[str]) -> bool:
        if not stem:
            return False

        compact_stem = re.sub(r"\s+", "", stem)
        compact_keywords = {re.sub(r"\s+", "", keyword) for keyword in keywords}
        if compact_stem in compact_keywords:
            return True

        parts = [part for part in re.split(r"[\s_\-]+", stem) if part]
        return bool(parts) and all(part in compact_keywords for part in parts)

    def _score_index_entries(self, keywords: List[str]) -> Dict[str, int]:
        scores: Dict[str, int] = {}

        for index_file in self.knowledge_path.rglob("data_structure.md"):
            try:
                lines = index_file.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                lines = index_file.read_text(encoding="gbk", errors="ignore").splitlines()
            except OSError:
                continue

            for idx, line in enumerate(lines):
                stripped = line.strip()
                if not stripped.startswith("- ") or stripped.startswith("- 用途："):
                    continue

                item_name = stripped[2:].strip().rstrip("/")
                description = ""
                if idx + 1 < len(lines):
                    next_line = lines[idx + 1].strip()
                    if next_line.startswith("- 用途："):
                        description = next_line.removeprefix("- 用途：").strip()

                haystack = f"{item_name} {description}".lower()
                hit_count = sum(1 for keyword in keywords if keyword in haystack)
                if not hit_count:
                    continue

                item_path = index_file.parent / item_name
                if item_path.is_file() and item_path.suffix.lower() in SUPPORTED_RETRIEVAL_EXTENSIONS:
                    scores[str(item_path)] = scores.get(str(item_path), 0) + hit_count * 10
                elif item_path.is_dir():
                    for file_path in self._iter_supported_files(item_path):
                        scores[str(file_path)] = scores.get(str(file_path), 0) + hit_count * 4

        return scores

    def _iter_supported_files(self, root: Path | None = None) -> Iterable[Path]:
        root = root or self.knowledge_path
        if not root.exists():
            return []

        files: List[Path] = []
        for file_path in root.rglob("*"):
            if not file_path.is_file():
                continue
            if file_path.name == "data_structure.md":
                continue
            if file_path.name.startswith("."):
                continue
            if file_path.suffix.lower() in SUPPORTED_RETRIEVAL_EXTENSIONS:
                files.append(file_path)
        return files

    def _next_candidate(
        self, candidates: List[RetrievalCandidate], searched_files: set[str]
    ) -> RetrievalCandidate | None:
        for candidate in candidates:
            if candidate.file_path not in searched_files:
                return candidate
        return None

    def _has_sufficient_context(self, snippets: List[RetrievedSnippet]) -> bool:
        return bool(snippets) and max(snippet.score for snippet in snippets) >= 8

    def _retrieve_from_file(
        self, file_path: str, keywords: List[str], focus_keywords: List[str]
    ) -> List[RetrievedSnippet]:
        path = Path(file_path)
        suffix = path.suffix.lower()

        if suffix in {".md", ".txt", ".log", ".csv", ".json"}:
            return self._retrieve_text_snippets(path, keywords, focus_keywords)
        if suffix == ".pdf":
            return self._retrieve_pdf_snippets(path, keywords, focus_keywords)
        if suffix in {".xlsx", ".xls"}:
            return self._retrieve_excel_snippets(path, keywords)
        return []

    def _retrieve_text_snippets(
        self, file_path: Path, keywords: List[str], focus_keywords: List[str]
    ) -> List[RetrievedSnippet]:
        section_snippets: List[RetrievedSnippet] = []
        if file_path.suffix.lower() == ".md":
            section_snippets = self._retrieve_markdown_section_snippets(file_path, keywords)

        hit_lines = self._find_text_hit_lines(file_path, keywords, focus_keywords)
        snippets: List[RetrievedSnippet] = []

        for line_no, matched_keywords, match_score in hit_lines[: self.MAX_SNIPPETS_PER_FILE]:
            if self._matches_focus_keyword(matched_keywords, focus_keywords):
                start = max(1, line_no - self.FOCUS_CONTEXT_BEFORE)
                end = line_no + self.FOCUS_CONTEXT_AFTER
            else:
                start = max(1, line_no - self.TEXT_CONTEXT_BEFORE)
                end = line_no + self.TEXT_CONTEXT_AFTER
            content = self._read_line_window(file_path, start, end)
            focus_summary = self._summarize_focus_table_window(
                content, matched_keywords, focus_keywords
            )
            if focus_summary:
                content = f"{focus_summary}\n\n{content}"
            snippets.append(
                RetrievedSnippet(
                    file_path=str(file_path),
                    content=self._trim_content(content, matched_keywords),
                    score=match_score,
                    location=f"lines {start}-{end}",
                    keywords=matched_keywords,
                )
            )

        combined = section_snippets + snippets
        deduped: List[RetrievedSnippet] = []
        seen_locations = set()
        for snippet in sorted(combined, key=lambda item: item.score, reverse=True):
            location_key = (snippet.file_path, snippet.location)
            if location_key in seen_locations:
                continue
            seen_locations.add(location_key)
            deduped.append(snippet)

        return deduped[: self.MAX_SNIPPETS_PER_FILE]

    def _retrieve_markdown_section_snippets(
        self, file_path: Path, keywords: List[str]
    ) -> List[RetrievedSnippet]:
        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return []

        headings = [
            (idx + 1, line.strip())
            for idx, line in enumerate(lines)
            if re.match(r"^#{1,6}\s+\S", line.strip())
        ]
        task_headings = [
            (line_no, heading)
            for line_no, heading in headings
            if self._is_task_heading(heading)
        ]
        if not headings:
            return []

        requested_actions = self._infer_task_suffixes(file_path, keywords)
        detail_labels = self._infer_detail_labels(file_path, keywords, requested_actions)
        candidates: List[tuple[int, int, str, List[str]]] = []

        for line_no, heading in task_headings:
            if requested_actions and not any(action in heading for action in requested_actions):
                continue

            lower_heading = heading.lower()
            matched = [keyword for keyword in keywords if keyword in lower_heading]
            if not matched:
                continue

            score = sum(self._keyword_weight(keyword) for keyword in matched) + 8
            score += self._task_heading_bonus(heading, keywords, requested_actions)
            if requested_actions:
                score += 8
            if detail_labels:
                score += 4
            score -= self._task_heading_extra_chars(heading, keywords, requested_actions)
            candidates.append((score, line_no, heading, matched))

        snippets: List[RetrievedSnippet] = []
        for score, line_no, _heading, matched in sorted(candidates, reverse=True)[:2]:
            next_heading = self._next_heading_after(task_headings, line_no)
            section_end = min(next_heading - 1 if next_heading else len(lines), line_no + 80)
            end = section_end

            detail_line = self._find_line_between(lines, line_no, section_end, detail_labels)
            if detail_line:
                end = min(section_end, detail_line + 8)

            content = self._format_line_window(lines, line_no, end)
            snippets.append(
                RetrievedSnippet(
                    file_path=str(file_path),
                    content=self._trim_content(content, matched + keywords),
                    score=score,
                    location=f"section lines {line_no}-{end}",
                    keywords=matched,
                )
            )

        return snippets

    def _is_task_heading(self, heading: str) -> bool:
        title = heading.lstrip("#").strip()
        if " - " not in title:
            return False
        left, right = [part.strip() for part in title.split(" - ", 1)]
        return bool(left and right)

    def _task_heading_bonus(
        self, heading: str, keywords: List[str], requested_actions: List[str]
    ) -> int:
        title = heading.lstrip("#").strip().lower()
        bonus = 0

        component_keywords = [
            keyword
            for keyword in keywords
            if len(keyword) >= 4 and any(char >= "\u4e00" for char in keyword)
        ]
        for component in sorted(component_keywords, key=len, reverse=True):
            for action in requested_actions or [""]:
                exact_title = f"{component} - {action}".strip().lower()
                if title == exact_title:
                    return bonus + 40
                if title.startswith(component) and (not action or action in title):
                    bonus = max(bonus, 12)

        return bonus

    def _task_heading_extra_chars(
        self, heading: str, keywords: List[str], requested_actions: List[str]
    ) -> int:
        title = heading.lstrip("#").strip().lower()
        left = title.split(" - ", 1)[0]
        components = [
            keyword
            for keyword in keywords
            if len(keyword) >= 4 and any(char >= "\u4e00" for char in keyword) and keyword in left
        ]
        if not components:
            return 0

        best = max(components, key=len)
        penalty = max(0, len(left) - len(best)) * 3

        if requested_actions and not any(title.endswith(action) for action in requested_actions):
            penalty += 10

        return penalty

    def _infer_task_suffixes(self, file_path: Path, keywords: List[str]) -> List[str]:
        keyword_set = set(keywords)
        suffixes = []
        for suffix in self._task_heading_suffixes(file_path):
            if suffix in keyword_set:
                suffixes.append(suffix)
        return suffixes

    def _task_heading_suffixes(self, file_path: Path) -> List[str]:
        suffixes: List[str] = []
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    stripped = line.strip()
                    if not self._is_task_heading(stripped):
                        continue
                    suffix = stripped.lstrip("#").strip().split(" - ", 1)[1].strip().lower()
                    if suffix and suffix not in suffixes:
                        suffixes.append(suffix)
        except OSError:
            return []
        return suffixes

    def _infer_detail_labels(
        self, file_path: Path, keywords: List[str], task_suffixes: List[str]
    ) -> tuple[str, ...]:
        keyword_set = set(keywords)
        labels = self._nearby_labels_after_task_headings(file_path, task_suffixes)
        return tuple(label for label in labels if label in keyword_set)

    def _nearby_labels_after_task_headings(
        self, file_path: Path, task_suffixes: List[str]
    ) -> List[str]:
        labels: List[str] = []
        try:
            lines = file_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except OSError:
            return labels

        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not self._is_task_heading(stripped):
                continue
            heading_suffix = stripped.lstrip("#").strip().split(" - ", 1)[1].strip().lower()
            if task_suffixes and heading_suffix not in task_suffixes:
                continue
            for lookahead in lines[idx + 1 : min(len(lines), idx + 40)]:
                label = lookahead.strip().lower()
                if self._looks_like_short_label(label) and label not in labels:
                    labels.append(label)
        return labels

    def _looks_like_short_label(self, text: str) -> bool:
        if not text or text.startswith("#") or text.startswith("<"):
            return False
        if len(text) > 20:
            return False
        if re.search(r"[。；;:：,.，]", text):
            return False
        return True

    def _next_heading_after(
        self, headings: List[tuple[int, str]], line_no: int
    ) -> int | None:
        for heading_line, _heading in headings:
            if heading_line > line_no:
                return heading_line
        return None

    def _find_line_between(
        self, lines: List[str], start: int, end: int, patterns: tuple[str, ...]
    ) -> int | None:
        if not patterns:
            return None

        for idx in range(max(start, 1), min(end, len(lines)) + 1):
            line = lines[idx - 1].lower()
            if any(pattern in line for pattern in patterns):
                return idx
        return None

    def _retrieve_pdf_snippets(
        self, file_path: Path, keywords: List[str], focus_keywords: List[str]
    ) -> List[RetrievedSnippet]:
        temp_path = self._extract_pdf_to_temp_text(file_path)
        if temp_path is None:
            return []

        try:
            snippets = self._retrieve_text_snippets(temp_path, keywords, focus_keywords)
            return [
                RetrievedSnippet(
                    file_path=str(file_path),
                    content=snippet.content,
                    score=snippet.score,
                    location=f"extracted text {snippet.location}",
                    keywords=snippet.keywords,
                )
                for snippet in snippets
            ]
        finally:
            try:
                temp_path.unlink()
            except OSError:
                pass

    def _retrieve_excel_snippets(
        self, file_path: Path, keywords: List[str]
    ) -> List[RetrievedSnippet]:
        snippets: List[RetrievedSnippet] = []

        try:
            excel_file = pd.ExcelFile(file_path)
        except Exception:
            return []

        for sheet_name in excel_file.sheet_names:
            if len(snippets) >= self.MAX_SNIPPETS_PER_FILE:
                break

            try:
                df = excel_file.parse(sheet_name=sheet_name, nrows=self.MAX_EXCEL_ROWS)
            except Exception:
                continue

            columns_text = " ".join(str(col) for col in df.columns).lower()
            column_hits = [kw for kw in keywords if kw in columns_text]
            if column_hits:
                preview = df.head(20).to_string(index=False)
                snippets.append(
                    RetrievedSnippet(
                        file_path=str(file_path),
                        content=self._trim_content(
                            f"[工作表: {sheet_name}]\n{preview}", column_hits
                        ),
                        score=len(column_hits),
                        location=f"sheet {sheet_name} first 20 rows",
                        keywords=column_hits,
                    )
                )
                continue

            for row_index, row in df.iterrows():
                row_text = " ".join(str(value) for value in row.tolist()).lower()
                row_hits = [kw for kw in keywords if kw in row_text]
                if not row_hits:
                    continue

                start = max(0, row_index - 5)
                end = min(len(df), row_index + 6)
                preview = df.iloc[start:end].to_string(index=False)
                snippets.append(
                    RetrievedSnippet(
                        file_path=str(file_path),
                        content=self._trim_content(
                            f"[工作表: {sheet_name}]\n{preview}", row_hits
                        ),
                        score=len(row_hits),
                        location=f"sheet {sheet_name} rows {start + 1}-{end}",
                        keywords=row_hits,
                    )
                )
                break

        return snippets

    def _count_text_hits(self, file_path: Path, keywords: List[str]) -> int:
        count = 0
        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    lower_line = line.lower()
                    if any(keyword in lower_line for keyword in keywords):
                        count += 1
                        if count >= 8:
                            break
        except OSError:
            return 0
        return count

    def _find_text_hit_lines(
        self, file_path: Path, keywords: List[str], focus_keywords: List[str]
    ) -> List[tuple[int, List[str], int]]:
        hits: List[tuple[int, List[str], int]] = []
        requested_actions = self._infer_task_suffixes(file_path, keywords)
        current_task_heading = ""

        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line_no, line in enumerate(handle, 1):
                    stripped = line.strip()
                    if self._is_task_heading(stripped):
                        current_task_heading = stripped.lower()

                    lower_line = line.lower()
                    matched = [keyword for keyword in keywords if keyword in lower_line]
                    if matched:
                        if self._is_wrong_task_action(
                            current_task_heading, requested_actions
                        ):
                            continue
                        matched = self._dedupe_contained_keywords(matched)
                        score = self._score_text_match(matched, focus_keywords)
                        hits.append((line_no, matched, score))
        except OSError:
            return []

        return sorted(hits, key=lambda item: (-item[2], item[0]))[
            : self.MAX_SNIPPETS_PER_FILE
        ]

    def _summarize_focus_table_window(
        self,
        content: str,
        matched_keywords: List[str],
        focus_keywords: List[str],
    ) -> str:
        if not self._matches_focus_keyword(matched_keywords, focus_keywords):
            return ""

        parsed_lines = self._parse_numbered_lines(content)
        if not parsed_lines:
            return ""

        for idx, (_line_no, text) in enumerate(parsed_lines):
            lower_text = text.lower()
            focus = next(
                (
                    keyword
                    for keyword in focus_keywords
                    if keyword in lower_text or lower_text in keyword
                ),
                "",
            )
            if not focus:
                continue

            headers = self._nearby_table_headers(parsed_lines[:idx])
            values = self._following_numeric_values(parsed_lines[idx + 1 :])
            if not values:
                continue

            summary_lines = ["[焦点行结构化提示]"]
            unit = self._nearest_unit(parsed_lines[:idx])
            if unit:
                summary_lines.append(f"单位: {unit}")
            summary_lines.append(f"焦点: {text}")
            if headers:
                summary_lines.append(f"上方表头候选: {' | '.join(headers)}")
            summary_lines.append(f"焦点行后首个数值: {values[0]}")
            summary_lines.append(f"焦点行后的连续数值: {' | '.join(values[:8])}")
            return "\n".join(summary_lines)

        return ""

    def _parse_numbered_lines(self, content: str) -> List[tuple[int, str]]:
        parsed: List[tuple[int, str]] = []
        for raw_line in content.splitlines():
            match = re.match(r"^\s*(\d+):\s*(.*)$", raw_line)
            if not match:
                continue
            text = match.group(2).strip()
            if text:
                parsed.append((int(match.group(1)), text))
        return parsed

    def _nearest_unit(self, previous_lines: List[tuple[int, str]]) -> str:
        for _line_no, text in reversed(previous_lines[-40:]):
            if "单位" in text:
                return text
        return ""

    def _nearby_table_headers(self, previous_lines: List[tuple[int, str]]) -> List[str]:
        labels: List[str] = []
        skip_pattern = re.compile(
            r"^(项目|币种|审计类型|调整前|调整后|减变动幅度|"
            r"上年同期增|同期增减变|期末比上年|[（(].*[）)]|%)$"
        )
        for _line_no, text in previous_lines[-45:]:
            if self._looks_like_table_value(text):
                continue
            if skip_pattern.search(text):
                continue
            if len(text) > 18:
                continue
            if any(token in text for token in ["本报告期", "年初至报告", "上年同期"]):
                labels.append(text)

        deduped: List[str] = []
        for label in labels:
            if label not in deduped:
                deduped.append(label)
        return deduped[:8]

    def _following_numeric_values(self, following_lines: List[tuple[int, str]]) -> List[str]:
        values: List[str] = []
        for _line_no, text in following_lines[:24]:
            if self._looks_like_table_value(text):
                values.append(text)
                continue
            if values:
                break
        return values

    def _looks_like_table_value(self, text: str) -> bool:
        return bool(
            re.fullmatch(
                r"[-+]?[\d,]+(?:\.\d+)?%?|不适用|适用",
                text.strip(),
            )
        )

    def _dedupe_contained_keywords(self, keywords: List[str]) -> List[str]:
        deduped: List[str] = []
        for keyword in sorted(set(keywords), key=lambda item: (-len(item), item)):
            if any(keyword in existing for existing in deduped):
                continue
            deduped.append(keyword)
        return deduped

    def _score_text_match(
        self, matched_keywords: List[str], focus_keywords: List[str]
    ) -> int:
        score = sum(self._keyword_weight(keyword) for keyword in matched_keywords)
        for focus_keyword in focus_keywords:
            if self._matches_focus_keyword(matched_keywords, [focus_keyword]):
                score += max(12, len(focus_keyword) * 3)
        return score

    def _matches_focus_keyword(
        self, matched_keywords: List[str], focus_keywords: List[str]
    ) -> bool:
        return any(
            focus_keyword == matched_keyword or focus_keyword in matched_keyword
            for focus_keyword in focus_keywords
            for matched_keyword in matched_keywords
        )

    def _is_wrong_task_action(
        self, task_heading: str, requested_actions: List[str]
    ) -> bool:
        if not task_heading or not requested_actions:
            return False

        if " - " not in task_heading:
            return False
        heading_action = task_heading.lstrip("#").strip().split(" - ", 1)[1].strip()
        if not heading_action:
            return False

        return heading_action not in requested_actions

    def _read_line_window(self, file_path: Path, start: int, end: int) -> str:
        lines: List[str] = []

        try:
            with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for line_no, line in enumerate(handle, 1):
                    if line_no < start:
                        continue
                    if line_no > end:
                        break
                    lines.append(f"{line_no}: {line.rstrip()}")
        except OSError:
            return ""

        return "\n".join(lines)

    def _format_line_window(self, lines: List[str], start: int, end: int) -> str:
        return "\n".join(
            f"{line_no}: {lines[line_no - 1].rstrip()}"
            for line_no in range(max(start, 1), min(end, len(lines)) + 1)
        )

    def _extract_pdf_to_temp_text(self, file_path: Path) -> Path | None:
        temp_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", encoding="utf-8", delete=False
        )
        temp_path = Path(temp_file.name)
        temp_file.close()

        try:
            result = subprocess.run(
                ["pdftotext", str(file_path), str(temp_path)],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if result.returncode == 0:
                return temp_path
        except (FileNotFoundError, subprocess.SubprocessError):
            pass

        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                with pdfplumber.open(file_path) as pdf:
                    for page_num, page in enumerate(pdf.pages, 1):
                        text = page.extract_text() or ""
                        if text:
                            handle.write(f"\n[第{page_num}页]\n{text}\n")
            return temp_path
        except Exception:
            try:
                temp_path.unlink()
            except OSError:
                pass
            return None

    def _fallback_previews(
        self, candidates: List[RetrievalCandidate]
    ) -> List[RetrievedSnippet]:
        previews: List[RetrievedSnippet] = []

        for candidate in candidates[:2]:
            path = Path(candidate.file_path)
            if path.suffix.lower() not in {".md", ".txt", ".log", ".csv", ".json"}:
                continue
            content = self._read_line_window(path, 1, 80)
            if content:
                previews.append(
                    RetrievedSnippet(
                        file_path=str(path),
                        content=self._trim_content(content, []),
                        score=1,
                        location="lines 1-80",
                        keywords=[],
                    )
                )

        return previews

    def _safe_relative(self, file_path: Path) -> str:
        try:
            return str(file_path.relative_to(self.knowledge_path))
        except ValueError:
            return str(file_path)

    def _trim_content(self, content: str, keywords: List[str]) -> str:
        if len(content) <= self.MAX_SNIPPET_CHARS:
            return content

        lower_content = content.lower()
        positions = [
            lower_content.find(keyword)
            for keyword in keywords
            if keyword and lower_content.find(keyword) >= 0
        ]
        center = min(positions) if positions else 0
        start = max(0, center - self.MAX_SNIPPET_CHARS // 2)
        end = min(len(content), start + self.MAX_SNIPPET_CHARS)
        prefix = "...省略前文...\n" if start > 0 else ""
        suffix = "\n...省略后文..." if end < len(content) else ""
        return f"{prefix}{content[start:end]}{suffix}"

    def _keyword_weight(self, keyword: str) -> int:
        if keyword.isdigit() and len(keyword) <= 2:
            return 1
        if re.fullmatch(r"[a-z0-9_-]{6,}", keyword):
            return 6
        if len(keyword) >= 6:
            return 5
        if len(keyword) >= 4:
            return 3
        return 1


class SimpleFileProcessor:
    """简化版文件处理器"""
    
    @staticmethod
    def extract_text_from_file(file_path: str) -> str:
        """
        从文件中提取文本内容
        
        Args:
            file_path: 文件路径
            
        Returns:
            提取的文本内容
        """
        file_ext = Path(file_path).suffix.lower()
        
        try:
            if file_ext == '.pdf':
                return SimpleFileProcessor._extract_text_from_pdf(file_path)
            elif file_ext in ['.xlsx', '.xls']:
                return SimpleFileProcessor._extract_text_from_excel(file_path)
            elif file_ext in ['.txt', '.md']:
                return SimpleFileProcessor._extract_text_from_text(file_path)
            else:
                # 对于其他类型的文件，尝试作为文本文件读取
                return SimpleFileProcessor._extract_text_from_text(file_path)
        except Exception as e:
            print(f"提取文件内容失败 {file_path}: {str(e)}")
            return ""
    
    @staticmethod
    def _extract_text_from_pdf(file_path: str) -> str:
        """从PDF文件提取文本"""
        text_parts = []
        
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    text = page.extract_text()
                    if text:
                        text_parts.append(f"[第{page_num}页]\n{text}")
        except Exception as e:
            print(f"PDF处理失败 {file_path}: {str(e)}")
            return ""
        
        return "\n".join(text_parts)
    
    @staticmethod
    def _extract_text_from_excel(file_path: str) -> str:
        """从Excel文件提取文本"""
        text_parts = []
        
        try:
            # 读取Excel文件的所有工作表
            excel_file = pd.ExcelFile(file_path)
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                # 添加工作表名称
                text_parts.append(f"[工作表: {sheet_name}]")
                
                # 添加前几行数据作为预览
                text_parts.append(df.head(20).to_string())
                
        except Exception as e:
            print(f"Excel处理失败 {file_path}: {str(e)}")
            return ""
        
        return "\n".join(text_parts)
    
    @staticmethod
    def _extract_text_from_text(file_path: str) -> str:
        """从文本文件提取文本"""
        try:
            # 尝试UTF-8编码
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            try:
                # 尝试GBK编码
                with open(file_path, 'r', encoding='gbk') as f:
                    return f.read()
            except Exception:
                return ""


class KnowledgeBaseQA:
    """基于知识库的问答系统"""
    
    def __init__(self, knowledge_path: str = None):
        """
        初始化问答系统
        
        Args:
            knowledge_path: 知识库根目录路径
        """
        self.knowledge_path = knowledge_path or os.path.join(project_root, "knowledge")
        self.llm_caller = LLMCaller()
        self.retriever = ProgressiveRetriever(self.knowledge_path)
    
    def extract_file_contents(self, file_paths: List[str]) -> List[Dict[str, str]]:
        """
        提取多个文件的内容
        
        Args:
            file_paths: 文件路径列表
            
        Returns:
            包含文件内容的字典列表
        """
        extracted_contents = []
        
        for file_path in file_paths:
            content = SimpleFileProcessor.extract_text_from_file(file_path)
            
            if content.strip():  # 只添加有内容的文件
                extracted_contents.append({
                    "file_path": file_path,
                    "content": content[:4000],  # 限制内容长度
                    "file_type": Path(file_path).suffix.lower()
                })
        
        return extracted_contents
    
    def generate_answer_prompt(self, question: str, file_contents: List[Dict[str, str]]) -> str:
        """
        生成回答问题的提示词
        
        Args:
            question: 用户问题
            file_contents: 文件内容列表
            
        Returns:
            用于大模型的提示词
        """
        # 从外部文件加载提示词模板
        prompt_file = os.path.join(project_root, "prompts", "qa_prompt.txt")
        
        prompt_template = ""
        if os.path.exists(prompt_file):
            with open(prompt_file, 'r', encoding='utf-8') as f:
                prompt_template = f.read()
        if not prompt_template:
            assert prompt_template, "未能加载提示词模板。"
        # 按来源文件分组，避免同一文件的多个片段被模型误解为多个文档。
        grouped_contents: Dict[str, List[str]] = {}
        for file_content in file_contents:
            grouped_contents.setdefault(file_content["file_path"], []).append(
                file_content["content"]
            )

        context_parts = []
        for file_idx, (file_path, snippets) in enumerate(grouped_contents.items(), 1):
            snippet_parts = [
                f"片段 {snippet_idx}:\n{snippet}"
                for snippet_idx, snippet in enumerate(snippets, 1)
            ]
            context_parts.append(
                f"来源文件 {file_idx}: {file_path}\n" + "\n\n".join(snippet_parts)
            )
        
        context = "\n\n".join(context_parts)
        
        # 使用模板格式化提示词
        prompt = prompt_template.format(context=context, question=question)
        
        return prompt
    
    def answer_question_with_sources(self, question: str) -> Dict[str, Any]:
        """
        回答用户问题，并返回命中的文件信息。
        
        Args:
            question: 用户问题
            
        Returns:
            包含回答和来源文件的字典
        """
        # 1. 渐进式检索相关片段
        print(f"正在渐进式检索与问题相关的上下文: {question}")
        snippets = self.retriever.retrieve(question)

        if not snippets:
            return {
                "answer": "未能找到与问题相关的知识库上下文。",
                "relevant_files": [],
                "extracted_files": [],
                "retrieved_snippets": [],
            }

        relevant_files = []
        seen_files = set()
        file_contents = []

        print(f"找到 {len(snippets)} 个相关上下文片段")
        for idx, snippet in enumerate(snippets, 1):
            if snippet.file_path not in seen_files:
                relevant_files.append(snippet.file_path)
                seen_files.add(snippet.file_path)
            print(f"  - {snippet.file_path} ({snippet.location})")
            file_contents.append(
                {
                    "file_path": snippet.file_path,
                    "content": (
                        f"[位置: {snippet.location}; 命中关键词: "
                        f"{', '.join(snippet.keywords) if snippet.keywords else '预览'}]\n"
                        f"{snippet.content}"
                    ),
                    "file_type": Path(snippet.file_path).suffix.lower(),
                }
            )

        # 3. 生成提示词
        prompt = self.generate_answer_prompt(question, file_contents)
        
        # 4. 使用大模型回答问题
        response = self.llm_caller.call_llm(prompt=prompt)
        
        return {
            "answer": response if response else "大模型未能生成有效回答。",
            "relevant_files": relevant_files,
            "extracted_files": relevant_files,
            "retrieved_snippets": [
                {
                    "file_path": snippet.file_path,
                    "location": snippet.location,
                    "keywords": snippet.keywords,
                    "score": snippet.score,
                }
                for snippet in snippets
            ],
        }

    def answer_question(self, question: str) -> str:
        """
        回答用户问题
        
        Args:
            question: 用户问题
            
        Returns:
            大模型的回答
        """
        result = self.answer_question_with_sources(question)
        return result["answer"]


def main():
    """主函数，用于测试和演示"""
    import argparse
    
    parser = argparse.ArgumentParser(description="基于知识库的问答系统")
    parser.add_argument("--question", "-q", type=str, required=True, 
                       help="用户的问题")
    parser.add_argument("--knowledge-path", "-k", type=str, 
                       default=os.path.join(project_root, "knowledge"),
                       help="知识库根目录路径")
    
    args = parser.parse_args()
    
    # 创建问答系统实例
    qa_system = KnowledgeBaseQA(knowledge_path=args.knowledge_path)
    
    print(f"用户问题：{args.question}")
    print("-" * 50)
    
    # 回答问题
    answer = qa_system.answer_question(args.question)
    
    print(f"回答：\n{answer}")


if __name__ == "__main__":
    main()
