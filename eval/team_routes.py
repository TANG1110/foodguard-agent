"""Small, transparent routing probe. No model or external service required."""
from agent.nodes.route import classify
from agent.team import plan

CASES = [
    ("健康证快到期了吗？进货台账要记什么？", {"license", "ledger"}),
    ("食品经营许可证何时延续？小规模纳税人有哪些优惠？", {"license", "tax"}),
    ("进货记录保存多久？增值税起征点是什么？", {"ledger", "tax"}),
    ("食品经营许可证什么时候到期？进货记录保存多久？增值税怎么查？", {"license", "ledger", "tax"}),
    ("发票信息如何核对；健康证明多久更新；供货凭证要留多久", {"tax", "license", "ledger"}),
    ("采购记录要写日期吗？备案材料有哪些？", {"ledger", "license"}),
    ("进货凭证如何保存？", {"ledger"}),
    ("经营许可证怎么延续？", {"license"}),
    ("小规模纳税人怎么查免税条件？", {"tax"}),
    ("健康证怎么更新，进货台账怎么保管", {"license", "ledger"}),
    ("换证要准备什么？采购记录怎么保存？", {"license", "ledger"}),
    ("进货台账需要记录供应商许可证号吗？", {"ledger"}),
]
MAPPING = {"license_check": "license", "tax_check": "tax", "policy_qa": "ledger"}


def main():
    base = team = deferred = 0
    for q, target in CASES:
        baseline = {MAPPING.get(classify(q))}
        try:
            roles = {x["role"] for x in plan(q)}
        except ValueError:
            deferred += 1
            roles = set()
        base += baseline == target
        team += roles == target
        print(q, sorted(target), sorted(baseline), sorted(roles))
    print(f"n={len(CASES)} single_exact={base} team_exact={team} deferred={deferred}")


if __name__ == "__main__":
    main()
