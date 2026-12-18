from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import Any, Dict, List, Literal, Optional, Union


DTYPE_MAP = {
    'int': int, 'float': float, 'bool': bool, 'str': str, 'list': list,
}
REVERSE_DTYPE_MAP = {v: k for k, v in DTYPE_MAP.items()}
REVERSE_DTYPE_MAP[str] = 'str'


WidgetType = Literal[
    "IntSlider", "FloatSlider", "IntText", "FloatText",
    "Checkbox", "Dropdown", "SelectMultiple",
    "Text", "Textarea", "DatePicker",
]


@dataclass
class ParamDef:
    """Declarative parameter definition for plugin auto-UI."""
    name: str
    dtype: type
    label: str = ""
    default: Any = None
    min: Optional[float] = None
    max: Optional[float] = None
    step: Optional[float] = None
    options: Optional[List[Any]] = None
    multiline: bool = False
    allow_custom: bool = False
    description: str = ""
    visible_if: Optional[VisibilityRule] = None
    enabled_if: Optional[VisibilityRule] = None
    layout_width: str = "350px"
    description_width: str = "130px"

    def __post_init__(self) -> None:
        if not self.label:
            self.label = self.name

    def widget_type(self) -> WidgetType:
        t = self.dtype
        if t is int:
            if self.options is not None:
                return "Dropdown"
            return "IntSlider" if (self.min is not None and self.max is not None) else "IntText"
        if t is float:
            if self.options is not None:
                return "Dropdown"
            return "FloatSlider" if (self.min is not None and self.max is not None) else "FloatText"
        if t is bool:
            return "Checkbox"
        if t is str:
            if self.options is not None:
                return "Dropdown"
            return "Textarea" if self.multiline else "Text"
        if t is list:
            return "SelectMultiple"
        if t in (type(None), Any):  # Any for dates etc.
            pass
        return "Text"

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "label": self.label,
            "dtype": REVERSE_DTYPE_MAP.get(self.dtype, "str"),
            "default": self.default,
        }
        if self.min is not None:
            d["min"] = self.min
        if self.max is not None:
            d["max"] = self.max
        if self.step is not None:
            d["step"] = self.step
        if self.options is not None:
            d["options"] = self.options
        if self.multiline:
            d["multiline"] = True
        if self.description:
            d["description"] = self.description
        if self.layout_width != "350px":
            d["layout_width"] = self.layout_width
        if self.description_width != "130px":
            d["description_width"] = self.description_width
        if self.visible_if is not None:
            d["visible_if"] = _rule_to_dict(self.visible_if)
        if self.enabled_if is not None:
            d["enabled_if"] = _rule_to_dict(self.enabled_if)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> ParamDef:
        kwargs = dict(d)
        dtype_name = kwargs.pop("dtype", "str")
        kwargs["dtype"] = DTYPE_MAP.get(dtype_name, str)
        for key in ("visible_if", "enabled_if"):
            if isinstance(kwargs.get(key), dict):
                kwargs[key] = _rule_from_dict(kwargs[key])
        return cls(**kwargs)

    def to_yaml(self) -> str:
        try:
            import yaml
            return yaml.dump(self.to_dict(), default_flow_style=False, sort_keys=False)
        except ImportError:
            return str(self.to_dict())

    @classmethod
    def from_yaml(cls, yaml_str: str) -> ParamDef:
        import yaml
        d = yaml.safe_load(yaml_str)
        return cls.from_dict(d)

    def to_grid_range(self) -> List[Any]:
        """Generate a grid of candidate values for this parameter for optimization.

        - For numeric params with min/max/step: evenly spaced range.
        - For params with options: the options list.
        - For bool: ``[False, True]``.
        - For other types: ``[self.default]`` if not None, else ``[]``.
        """
        t = self.dtype
        if t is bool:
            return [False, True]
        if self.options is not None:
            return list(self.options)
        if t in (int, float) and self.min is not None and self.max is not None:
            step = self.step if self.step is not None else (1 if t is int else 0.1)
            if step <= 0:
                raise ValueError("ParamDef.step must be positive")
            if self.max < self.min:
                raise ValueError("ParamDef.max must be >= min")
            vals: List[Any] = []
            val = self.min
            if t is int:
                while val <= self.max:
                    vals.append(int(val))
                    val += step
            else:
                while val <= self.max + step * 0.5:
                    vals.append(round(float(val), 6))
                    val += step
            return vals
        if self.default is not None:
            return [self.default]
        return []

    @staticmethod
    def grid_from_schema(schema: List[ParamDef],
                         filter_fn=None) -> List[Dict[str, Any]]:
        """Generate all parameter combinations from a schema for grid search.

        Args:
            schema: List of ParamDef (from a plugin or strategy).
            filter_fn: Optional callable ``(param_name, value) -> bool`` to
                       skip invalid combos.

        Returns:
            List of param dicts, one per combination.
        """
        if filter_fn is None:
            filter_fn = lambda _name, _val: True  # noqa
        ranges = [p.to_grid_range() for p in schema]
        if not ranges:
            return []
        names = [p.name for p in schema]
        combos: List[Dict[str, Any]] = []
        for values in product(*ranges):
            if not all(filter_fn(n, v) for n, v in zip(names, values)):
                continue
            combos.append(dict(zip(names, values)))
        return combos


@dataclass
class ActionDef:
    """Declarative action definition (maps to a Button)."""
    name: str
    label: str
    button_style: str = ""
    icon: str = ""
    layout_width: str = "200px"
    handler_name: str = ""


@dataclass
class SectionDef:
    """Declarative section element (heading / info / HTML / divider)."""
    kind: Literal["heading", "info", "html", "divider"]
    content: str = ""
    level: int = 2


@dataclass
class VisibilityCondition:
    field: str
    operator: Literal["eq", "neq", "in", "not_in", "contains",
                       "gt", "gte", "lt", "lte"]
    value: Any


@dataclass
class VisibilityRule:
    effect: Literal["hide", "disable"] = "hide"
    logic: Literal["and", "or"] = "and"
    conditions: List[Union[VisibilityCondition, VisibilityRule]] = field(default_factory=list)
    targets: List[str] = field(default_factory=list)


@dataclass
class GroupDef:
    """Declarative container definition (Accordion / HBox / VBox)."""
    kind: Literal["accordion", "hbox", "vbox"]
    title: str = ""
    children: List[str] = field(default_factory=list)
    collapsible: bool = True



def _rule_to_dict(rule: "VisibilityRule") -> Dict[str, Any]:
    return {
        "effect": rule.effect,
        "logic": rule.logic,
        "targets": list(rule.targets),
        "conditions": [
            _rule_to_dict(c) if isinstance(c, VisibilityRule)
            else {"field": c.field, "operator": c.operator, "value": c.value}
            for c in rule.conditions
        ],
    }


def _rule_from_dict(data: Dict[str, Any]) -> "VisibilityRule":
    conditions = []
    for c in data.get("conditions", []):
        if "conditions" in c:
            conditions.append(_rule_from_dict(c))
        else:
            conditions.append(VisibilityCondition(
                field=c["field"], operator=c["operator"], value=c["value"]))
    return VisibilityRule(
        effect=data.get("effect", "hide"),
        logic=data.get("logic", "and"),
        conditions=conditions,
        targets=data.get("targets", []),
    )
