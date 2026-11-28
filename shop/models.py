"""门店域：档案模型。

为什么单独建一个包（而不是塞进 agent/nodes）：
    门店档案是**长期事实**，不是"这一轮对话的临时状态"。
    它要被检索过滤（按 city）、被到期计算读、被报告写、被以后的多轮记忆引用。
    放在 Agent 节点里会让"数据"和"流程"耦合，换个入口（CLI/Web/飞书）就复用不了。

字段设计原则：
- 只存**不可推导**的事实（业态、面积、证照号、发证日）。能算出来的（剩余天数、风险等级）绝不入库，
  否则日期一变全库要回填。
- 日期统一存 ISO 字符串（YYYY-MM-DD），解析集中在 model 层，避免各处各自 date.fromisoformat。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


@dataclass
class LicenseItem:
    """一张证照（可以是店里的一张证，也可以是某个员工的健康证明）。"""

    type: str                        # 证照名称，如「食品经营许可证」「从业人员健康证明」
    expire_date: str = ""            # 到期日 YYYY-MM-DD；备案类没有到期日就留空
    issue_date: str = ""             # 发证日
    number: str = ""                 # 证号（可脱敏后存）
    holder: str = ""                 # 个人证照的持有人（门店证照留空）
    note: str = ""

    @property
    def expire(self) -> date | None:
        return _parse_date(self.expire_date)

    @property
    def issue(self) -> date | None:
        return _parse_date(self.issue_date)

    def display_name(self) -> str:
        if self.holder:
            return f"{self.type}（{self.holder}）"
        return self.type


@dataclass
class StoreProfile:
    """一个门店的档案。这是 Agent 的"长期记忆"里最硬的那部分。"""

    name: str
    city: str = "上海"
    district: str = ""
    format: str = ""                 # 业态：奶茶店 / 小吃店 / 简餐 / 早餐店
    area_sqm: float = 0.0
    employees: int = 0
    licenses: list[LicenseItem] = field(default_factory=list)
    notes: str = ""

    # ---------------- 序列化

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StoreProfile":
        licenses = [LicenseItem(**item) for item in data.get("licenses", [])]
        return cls(
            name=data.get("name", "未命名门店"),
            city=data.get("city", "上海"),
            district=data.get("district", ""),
            format=data.get("format", ""),
            area_sqm=float(data.get("area_sqm", 0) or 0),
            employees=int(data.get("employees", 0) or 0),
            licenses=licenses,
            notes=data.get("notes", ""),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "StoreProfile":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
