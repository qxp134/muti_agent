"""
知识图谱工具（简化版）

面试重点：
1. 知识图谱在 RAG 中的作用
2. 实体关系抽取
3. 图查询语言（Cypher / SPARQL）
4. 与向量检索的互补性

注意：这是一个简化实现，生产环境建议使用 Neo4j
"""

from typing import Any, Optional

from backend.core.logging import get_logger

logger = get_logger(__name__)


class KnowledgeGraph:
    """
    知识图谱封装（简化版，基于内存存储）

    面试点：为什么需要知识图谱？
    - 处理复杂关系查询（如"A和B有什么关系"）
    - 多跳推理
    - 结构化知识存储
    - 与向量检索互补（向量擅长语义匹配，图谱擅长关系推理）
    """

    def __init__(self):
        # 简化的三元组存储：(subject, predicate, object)
        self.triples: list[tuple[str, str, str]] = []

        # 实体索引：快速查找相关实体
        self.entity_index: dict[str, list[int]] = {}

        logger.info("knowledge_graph_initialized")

    def add_triple(self, subject: str, predicate: str, obj: str) -> None:
        """
        添加三元组

        Args:
            subject: 主体（如 "Python"）
            predicate: 谓语（如 "是一种"）
            obj: 客体（如 "编程语言"）
        """
        index = len(self.triples)
        self.triples.append((subject, predicate, obj))

        # 更新索引
        for entity in [subject, obj]:
            if entity not in self.entity_index:
                self.entity_index[entity] = []
            self.entity_index[entity].append(index)

        logger.debug("triple_added", subject=subject, predicate=predicate, object=obj)

    def add_triples(self, triples: list[tuple[str, str, str]]) -> None:
        """批量添加三元组"""
        for triple in triples:
            self.add_triple(*triple)

    def query_by_entity(self, entity: str) -> list[dict[str, str]]:
        """
        查询与实体相关的所有关系

        Args:
            entity: 查询的实体

        Returns:
            关系列表，每项包含 subject, predicate, object
        """
        results = []

        if entity in self.entity_index:
            for index in self.entity_index[entity]:
                s, p, o = self.triples[index]
                results.append({
                    "subject": s,
                    "predicate": p,
                    "object": o,
                    "relation": f"{s} {p} {o}",
                })

        logger.info("entity_query_completed", entity=entity, results=len(results))
        return results

    def query_by_relation(self, predicate: str) -> list[dict[str, str]]:
        """
        查询特定类型的所有关系

        Args:
            predicate: 谓语/关系类型

        Returns:
            关系列表
        """
        results = []

        for s, p, o in self.triples:
            if p == predicate:
                results.append({
                    "subject": s,
                    "predicate": p,
                    "object": o,
                    "relation": f"{s} {p} {o}",
                })

        return results

    def find_path(
        self,
        start_entity: str,
        end_entity: str,
        max_depth: int = 3,
    ) -> list[list[str]]:
        """
        查找两个实体之间的路径（BFS）

        面试点：图遍历算法的应用
        - BFS 适合找最短路径
        - DFS 适合找所有路径
        - 限制深度防止无限循环

        Args:
            start_entity: 起始实体
            end_entity: 目标实体
            max_depth: 最大搜索深度

        Returns:
            路径列表，每条路径是实体/关系的序列
        """
        if start_entity not in self.entity_index:
            return []

        if start_entity == end_entity:
            return [[start_entity]]

        # BFS 搜索
        from collections import deque

        queue = deque([(start_entity, [start_entity])])
        visited = {start_entity}
        paths = []

        while queue and len(paths) < 5:  # 限制返回路径数量
            current, path = queue.popleft()

            if len(path) > max_depth * 2:  # 路径长度 = 实体 + 关系
                continue

            # 查找相邻实体
            for index in self.entity_index.get(current, []):
                s, p, o = self.triples[index]

                # 检查两个方向
                for neighbor in ([s, p, o] if current == o else [o, p, s] if current == s else []):
                    next_entity = neighbor[0] if len(neighbor) == 1 else (o if current == s else s)

                    if next_entity not in visited:
                        new_path = path + [p, next_entity]

                        if next_entity == end_entity:
                            paths.append(new_path)
                        else:
                            visited.add(next_entity)
                            queue.append((next_entity, new_path))

        logger.info(
            "path_query_completed",
            start=start_entity,
            end=end_entity,
            paths_found=len(paths),
        )

        return paths

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        语义搜索（简化版：关键词匹配）

        生产环境应该：
        1. 对三元组做 embedding
        2. 使用向量检索
        3. 结合图结构做重排序

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            匹配的三元组列表
        """
        results = []
        query_lower = query.lower()

        for s, p, o in self.triples:
            # 简单的关键词匹配
            score = 0.0
            if query_lower in s.lower():
                score += 0.4
            if query_lower in p.lower():
                score += 0.3
            if query_lower in o.lower():
                score += 0.3

            if score > 0:
                results.append({
                    "subject": s,
                    "predicate": p,
                    "object": o,
                    "relation": f"{s} {p} {o}",
                    "score": score,
                })

        # 按分数排序
        results.sort(key=lambda x: x["score"], reverse=True)

        logger.info(
            "kg_search_completed",
            query=query[:50],
            results_count=len(results[:top_k]),
        )

        return results[:top_k]

    def get_stats(self) -> dict[str, Any]:
        """获取统计信息"""
        return {
            "triple_count": len(self.triples),
            "entity_count": len(self.entity_index),
        }


# 全局实例
_kg_instance: Optional[KnowledgeGraph] = None


def get_knowledge_graph() -> KnowledgeGraph:
    """获取知识图谱实例（单例）"""
    global _kg_instance
    if _kg_instance is None:
        _kg_instance = KnowledgeGraph()
        # 添加一些示例数据
        _init_sample_data(_kg_instance)
    return _kg_instance


def _init_sample_data(kg: KnowledgeGraph) -> None:
    """初始化示例数据"""
    sample_triples = [
        ("RAG", "是一种", "AI技术"),
        ("RAG", "全称是", "Retrieval-Augmented Generation"),
        ("RAG", "结合了", "检索系统"),
        ("RAG", "结合了", "生成模型"),
        ("LangGraph", "是一个", "Agent框架"),
        ("LangGraph", "用于构建", "状态机工作流"),
        ("LangGraph", "由", "LangChain团队"),
        ("向量数据库", "用于存储", "嵌入向量"),
        ("ChromaDB", "是一个", "向量数据库"),
        ("ChromaDB", "支持", "本地部署"),
        ("智谱AI", "提供了", "GLM模型"),
        ("GLM", "是一个", "大语言模型"),
        ("大语言模型", "可以用于", "文本生成"),
        ("大语言模型", "可以用于", "对话系统"),
    ]

    kg.add_triples(sample_triples)
    logger.info("sample_kg_data_initialized", triple_count=len(sample_triples))
