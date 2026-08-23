import math
import re
from typing import Optional


class SkillMatcher:
    """Skill 匹配器：基于 TF-IDF 的查询匹配。"""

    def __init__(self):
        self._skills: dict[str, dict] = {}
        self._corpus: list[str] = []
        self._df: dict[str, int] = {}
        self._n_docs: int = 0

    def index_skills(self, skills: dict[str, dict]) -> None:
        """索引 skills，构建 TF-IDF 所需的语料库。"""
        self._skills = skills
        self._corpus = []
        self._df = {}
        self._n_docs = len(skills)

        for name, info in skills.items():
            description = info.get("description", "")
            tokens = self._tokenize(description)
            self._corpus.append(" ".join(tokens))

            for token in set(tokens):
                self._df[token] = self._df.get(token, 0) + 1

    def match(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """根据查询匹配最相关的 skills。"""
        if not self._skills:
            return []

        query_tokens = self._tokenize(query)
        scores = []

        for name, info in self._skills.items():
            description = info.get("description", "")
            desc_tokens = self._tokenize(description)

            overlap_score = self._overlap_score(query_tokens, desc_tokens)
            tfidf_score = self._tfidf_score(query_tokens, desc_tokens)
            combined = 0.4 * overlap_score + 0.6 * tfidf_score

            scores.append((name, combined))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _tokenize(self, text: str) -> list[str]:
        """简单分词：按空格和标点符号分割，转为小写。"""
        text = text.lower()
        tokens = re.findall(r'[\w]+', text)
        return tokens

    def _overlap_score(self, query_tokens: list[str], desc_tokens: list[str]) -> float:
        """计算关键词重叠分数（Jaccard 相似度）。"""
        q_set = set(query_tokens)
        d_set = set(desc_tokens)

        if not q_set or not d_set:
            return 0.0

        intersection = q_set & d_set
        union = q_set | d_set

        return len(intersection) / len(union) if union else 0.0

    def _tfidf_score(self, query_tokens: list[str], desc_tokens: list[str]) -> float:
        """计算 TF-IDF 分数。"""
        if not desc_tokens or not query_tokens:
            return 0.0

        score = 0.0
        desc_len = len(desc_tokens)

        for term in set(query_tokens):
            tf = desc_tokens.count(term)
            if tf == 0:
                continue

            df = self._df.get(term, 0)
            idf = math.log((1 + self._n_docs) / (1 + df)) + 1

            tf_norm = tf / (desc_len + 1e-6)
            score += tf_norm * idf

        score = score / (math.sqrt(desc_len) + 1e-6)
        return score

    def explain_match(self, query: str, skill_name: str) -> dict:
        """解释匹配原因。"""
        if skill_name not in self._skills:
            return {"error": f"Skill '{skill_name}' 不存在"}

        info = self._skills[skill_name]
        description = info.get("description", "")

        query_tokens = set(self._tokenize(query))
        desc_tokens = set(self._tokenize(description))

        matched_tokens = query_tokens & desc_tokens

        return {
            "skill": skill_name,
            "description": description,
            "query_tokens": list(query_tokens),
            "matched_tokens": list(matched_tokens),
            "match_count": len(matched_tokens),
            "total_query_terms": len(query_tokens),
        }