"""检索验收：用 5 个真实业务问题跑混合检索，打印 top3 与命中的条文号。

这是第 2 步的「可复现验收」：语料换了、索引重建了，用一组固定问题证明链路没坏。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.retriever import HybridRetriever  # noqa: E402

CASES = [
    ("从业人员健康证要多久体检一次？", ["11.1.2", "第四十五条", "第三十二条"]),
    ("进货查验记录和凭证要保存多久？", ["13.5.4", "13.5"]),
    ("配送直接入口食品必须用封签吗？不封签骑手能拒送吗？", ["第四十一条", "第九十八条"]),
    ("奶茶店月销售额 8 万，还要交增值税吗？", ["起征点", "10万", "10 万"]),
    ("上海开一家 20 平米小吃店，要办食品经营许可证还是备案？", ["备案", "许可"]),
    ("员工还没办健康证，能不能先上班？被查到怎么罚？", ["第四十五条", "11.1.2", "第一百二十六条"]),
    ("我们这种小店一年卖多少钱以内算小规模纳税人？", ["五百万元", "500万", "第九条"]),
    ("个体户开小吃店，经营所得的个人所得税怎么算？", ["经营所得", "35", "五级"]),
    ("店里没建进货台账，市场监管局会怎么处理？", ["第一百二十六条", "进货查验", "13.5", "第六十一条"]),
]


def main() -> None:
    retriever = HybridRetriever()
    total_hit = 0
    for idx, (query, expect) in enumerate(CASES, start=1):
        hits = retriever.search(query, city="上海", top_n=3)
        print(f"\n[{idx}] {query}")
        print("=" * 72)
        ok = False
        for j, h in enumerate(hits, start=1):
            mark = ""
            if any(e in h.text or e in h.article for e in expect):
                ok = True
                mark = "  <= 预期条文"
            print(f"  {j}. {h.citation} | vec={h.vector_rank} bm25={h.bm25_rank} | {h.text[:96].replace(chr(10), ' ')}{mark}")
        print("  结论:", "命中" if ok else "未命中预期条文，需人工看一眼")
        total_hit += int(ok)
    print(f"\n总体：{total_hit}/{len(CASES)} 命中预期条文")


if __name__ == "__main__":
    main()
