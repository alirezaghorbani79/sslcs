"""JSON-schema helpers for structured LLM output."""

from typing import cast

from pydantic import BaseModel, JsonValue

type JsonObject = dict[str, JsonValue]


class SchemaError(ValueError):
    pass


def inline_refs(schema: JsonObject) -> JsonObject:
    """Replace every local ``$ref`` with its ``$defs`` definition and drop ``$defs``.

    Some structured-output backends only accept self-contained schemas. Recursive schemas cannot
    be inlined and raise ``SchemaError``.
    """
    defs = cast(JsonObject, schema.get("$defs", {}))

    def resolve(node: JsonValue, stack: tuple[str, ...]) -> JsonValue:
        if isinstance(node, list):
            return [resolve(item, stack) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str):
            name = ref.removeprefix("#/$defs/")
            if name == ref or name not in defs:
                raise SchemaError(f"unsupported or unknown $ref {ref!r}")
            if name in stack:
                raise SchemaError(f"recursive schema through {name!r} cannot be inlined")
            siblings = {k: v for k, v in node.items() if k != "$ref"}
            target = resolve(defs[name], (*stack, name))
            assert isinstance(target, dict)
            return {**target, **{k: resolve(v, stack) for k, v in siblings.items()}}
        return {k: resolve(v, stack) for k, v in node.items() if k != "$defs"}

    result = resolve(schema, ())
    assert isinstance(result, dict)
    return result


def output_schema(model: type[BaseModel]) -> JsonObject:
    """Self-contained JSON schema describing ``model`` as the LLM should produce it."""
    return inline_refs(cast(JsonObject, model.model_json_schema()))
