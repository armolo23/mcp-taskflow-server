"""Taskflow MCP server implementing the hierarchical bounded-context pattern."""

from __future__ import annotations

import asyncio, json, math, random, weakref
from dataclasses import dataclass, field
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

import mcp.types as types
from mcp.server.lowlevel.server import NotificationOptions, Server
from mcp.server.session import ServerSession
from mcp.server.stdio import stdio_server
from mcp.shared.context import RequestContext


@dataclass
class Note:
    id: int
    title: str
    body: str
    tags: set[str] = field(default_factory=set)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "title": self.title, "body": self.body, "tags": sorted(self.tags)}


class Metrics(BaseModel):
    rmse: float = Field(..., ge=0)
    mae: float = Field(..., ge=0)
    r2: float

    model_config = ConfigDict(title="BaselineMetrics", extra="forbid")


@dataclass
class SessionState:
    current_task: str | None = None
    tagging_target: int | None = None
    notes: dict[int, Note] = field(default_factory=dict)
    next_note_id: int = 1
    mlops_data: list[tuple[float, float]] | None = None
    mlops_weights: tuple[float, float] | None = None
    mlops_metrics: Metrics | None = None
    log_level: str | None = None

    def reset(self) -> None:
        self.current_task = None
        self.tagging_target = None
        self.mlops_data = None
        self.mlops_weights = None
        self.mlops_metrics = None


_STATE = weakref.WeakKeyDictionary[ServerSession, SessionState]()


def state_for(session: ServerSession) -> SessionState:
    if session not in _STATE:
        _STATE[session] = SessionState()
    return _STATE[session]


class ToolContext:
    def __init__(self, ctx: RequestContext[Any, Any, Any]):
        self._ctx = ctx

    @property
    def session(self) -> ServerSession:
        return self._ctx.session

    @property
    def state(self) -> SessionState:
        return state_for(self.session)

    async def info(self, message: str) -> None:
        await self.session.send_log_message(
            "info", message, logger="taskflow", related_request_id=str(self._ctx.request_id)
        )

    async def progress(self, step: int, total: int, message: str) -> None:
        meta = self._ctx.meta
        if meta and meta.progressToken is not None:
            await self.session.send_progress_notification(
                meta.progressToken,
                step,
                total=total,
                message=message,
                related_request_id=str(self._ctx.request_id),
            )

    async def refresh_tools(self) -> None:
        await self.session.send_tool_list_changed()


def text_block(message: str) -> types.TextContent:
    return types.TextContent(type="text", text=message)


def require_task(state: SessionState, expected: str) -> None:
    if state.current_task != expected:
        raise ValueError(f"Task '{expected}' is not active. Use start_task first.")


def compute_metrics(data: list[tuple[float, float]], weights: tuple[float, float]) -> Metrics:
    slope, intercept = weights
    residuals = [(slope * x + intercept) - y for x, y in data]
    mse = sum(r * r for r in residuals) / len(residuals)
    mae = sum(abs(r) for r in residuals) / len(residuals)
    mean_y = sum(y for _, y in data) / len(data)
    ss_tot = sum((y - mean_y) ** 2 for _, y in data)
    ss_res = sum(r * r for r in residuals)
    r2 = 1 - (ss_res / ss_tot) if ss_tot else 1.0
    return Metrics(rmse=math.sqrt(mse), mae=mae, r2=r2)


def visible_tools(state: SessionState) -> list[str]:
    if state.current_task == "notes":
        base = ["complete_task", "cancel_task", "notes_open_tagging"]
        extra = (
            ["notes_create", "notes_list", "notes_search"]
            if state.tagging_target is None
            else ["notes_add_tag", "notes_remove_tag"]
        )
        return base + extra
    if state.current_task == "mlops":
        return [
            "complete_task",
            "cancel_task",
            "mlops_generate_data",
            "mlops_train_baseline",
            "mlops_report_metrics",
        ]
    return ["start_task", "complete_task", "cancel_task"]


def obj(
    required: Sequence[str] = (), props: dict[str, Any] | None = None, *, additional: bool = False
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": props or {},
        "required": list(required),
        "additionalProperties": additional,
    }


NOTE_SCHEMA = obj(
    ["id", "title", "body", "tags"],
    {
        "id": {"type": "integer", "minimum": 1},
        "title": {"type": "string"},
        "body": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
)
NOTES_SCHEMA = obj(["notes"], {"notes": {"type": "array", "items": NOTE_SCHEMA}})
METRICS_SCHEMA = Metrics.model_json_schema(by_alias=True)


TOOL_INFO = {
    "start_task": dict(
        desc="Select a bounded context workflow. Supported tasks: 'notes' and 'mlops'.",
        input=obj(["task"], {"task": {"type": "string", "enum": ["notes", "mlops"]}}),
        output=obj(
            ["status", "task"],
            {"status": {"type": "string"}, "task": {"type": "string"}},
            additional=True,
        ),
    ),
    "complete_task": dict(
        desc="Finalize the active task and summarize results.",
        output=obj(
            ["status"], {"status": {"type": "string"}, "task": {"type": "string"}}, additional=True
        ),
    ),
    "cancel_task": dict(
        desc="Abort the active task and return to the entrypoint.",
        output=obj(["status"], {"status": {"type": "string"}}, additional=True),
    ),
    "notes_create": dict(
        desc="Create a new note.",
        input=obj(["title", "body"], {"title": {"type": "string"}, "body": {"type": "string"}}),
        output=obj(["note"], {"note": NOTE_SCHEMA}),
    ),
    "notes_list": dict(desc="List all captured notes.", output=NOTES_SCHEMA),
    "notes_search": dict(
        desc="Search notes by substring.",
        input=obj(["query"], {"query": {"type": "string", "minLength": 1}}),
        output=obj(
            ["query", "matches"],
            {"query": {"type": "string"}, "matches": {"type": "array", "items": NOTE_SCHEMA}},
        ),
    ),
    "notes_open_tagging": dict(
        desc="Enter the tagging submenu for a note.",
        input=obj(
            props={"note_id": {"type": "integer", "minimum": 1}, "close": {"type": "boolean"}}
        ),
        output=obj(
            ["status"], {"status": {"type": "string"}, "note": NOTE_SCHEMA}, additional=True
        ),
    ),
    "notes_add_tag": dict(
        desc="Attach a tag to the active note.",
        input=obj(
            ["tag"],
            {
                "tag": {"type": "string", "minLength": 1},
                "note_id": {"type": "integer", "minimum": 1},
            },
        ),
        output=obj(["note"], {"note": NOTE_SCHEMA}),
    ),
    "notes_remove_tag": dict(
        desc="Remove a tag from the active note.",
        input=obj(
            ["tag"],
            {
                "tag": {"type": "string", "minLength": 1},
                "note_id": {"type": "integer", "minimum": 1},
            },
        ),
        output=obj(["note"], {"note": NOTE_SCHEMA}),
    ),
    "mlops_generate_data": dict(
        desc="Generate synthetic regression samples.",
        input=obj(
            ["n", "noise"],
            {"n": {"type": "integer", "minimum": 10}, "noise": {"type": "number", "minimum": 0}},
        ),
        output=obj(
            ["samples", "noise", "preview"],
            {
                "samples": {"type": "integer"},
                "noise": {"type": "number"},
                "preview": {
                    "type": "array",
                    "items": obj(["x", "y"], {"x": {"type": "number"}, "y": {"type": "number"}}),
                },
            },
        ),
    ),
    "mlops_train_baseline": dict(
        desc="Fit a simple baseline model while streaming progress.",
        input=obj(["steps"], {"steps": {"type": "integer", "minimum": 10}}),
        output=obj(
            ["weights", "samples"],
            {
                "weights": obj(
                    ["slope", "intercept"],
                    {"slope": {"type": "number"}, "intercept": {"type": "number"}},
                ),
                "samples": {"type": "integer"},
            },
        ),
    ),
    "mlops_report_metrics": dict(
        desc="Return the latest regression metrics.", output=METRICS_SCHEMA
    ),
}


server = Server(
    name="Taskflow MCP",
    version="1.0.0",
    instructions="Reference implementation for hierarchical MCP tools.",
)


async def _tag_target(state: SessionState, arguments: dict[str, Any]) -> Note:
    note_id = arguments.get("note_id")
    target = int(note_id) if note_id is not None else state.tagging_target
    if target is None:
        raise ValueError("Open tagging mode or provide note_id.")
    note = state.notes.get(target)
    if note is None:
        raise ValueError(f"Unknown note_id '{target}'.")
    return note


async def call_tool(name: str, arguments: dict[str, Any] | None) -> Any:
    ctx = ToolContext(server.request_context)
    args = arguments or {}
    state = ctx.state
    match name:
        case "start_task":
            task = args.get("task")
            if task not in {"notes", "mlops"}:
                raise ValueError("Supported tasks are 'notes' and 'mlops'.")
            if state.current_task and state.current_task != task:
                content, structured = [
                    text_block(f"Finish '{state.current_task}' before switching to '{task}'.")
                ], {"status": "blocked"}
            elif state.current_task == task:
                content, structured = [text_block(f"Already in '{task}'.")], {
                    "status": "unchanged",
                    "task": task,
                }
            else:
                state.current_task = task
                state.tagging_target = None
                state.mlops_data = None
                state.mlops_weights = None
                state.mlops_metrics = None
                await ctx.refresh_tools()
                content, structured = [text_block(f"Entered '{task}' workflow.")], {
                    "status": "ready",
                    "task": task,
                }
        case "complete_task":
            if not state.current_task:
                content, structured = [text_block("No active task to complete.")], {
                    "status": "idle"
                }
            else:
                summary: dict[str, Any] = {"status": "completed", "task": state.current_task}
                if state.current_task == "notes":
                    summary["notes"] = {"count": len(state.notes)}
                else:
                    if state.mlops_weights:
                        slope, intercept = state.mlops_weights
                        summary["weights"] = {"slope": slope, "intercept": intercept}
                    if state.mlops_metrics:
                        summary["metrics"] = state.mlops_metrics.model_dump()
                state.reset()
                await ctx.refresh_tools()
                content, structured = [text_block("Task completed.")], summary
        case "cancel_task":
            if not state.current_task:
                content, structured = [text_block("Already idle.")], {"status": "idle"}
            else:
                task = state.current_task
                state.reset()
                await ctx.refresh_tools()
                content, structured = [text_block(f"Cancelled '{task}'.")], {
                    "status": "cancelled",
                    "task": task,
                }
        case "notes_create":
            require_task(state, "notes")
            title = str(args.get("title", "")).strip()
            body = str(args.get("body", "")).strip()
            if not title or not body:
                raise ValueError("Both title and body are required.")
            note = Note(id=state.next_note_id, title=title, body=body)
            state.notes[note.id] = note
            state.next_note_id += 1
            content, structured = [text_block(f"Saved note #{note.id} '{note.title}'.")], {
                "note": note.as_dict()
            }
        case "notes_list":
            require_task(state, "notes")
            notes = [note.as_dict() for note in state.notes.values()]
            content, structured = [text_block(f"Found {len(notes)} notes.")], {"notes": notes}
        case "notes_search":
            require_task(state, "notes")
            query = str(args.get("query", "")).strip().lower()
            if not query:
                raise ValueError("Provide a non-empty query.")
            matches = [
                note.as_dict()
                for note in state.notes.values()
                if query in note.title.lower() or query in note.body.lower()
            ]
            content, structured = [text_block(f"Matched {len(matches)} notes for '{query}'.")], {
                "query": query,
                "matches": matches,
            }
        case "notes_open_tagging":
            require_task(state, "notes")
            if args.get("close"):
                state.tagging_target = None
                await ctx.refresh_tools()
                content, structured = [text_block("Closed tagging mode.")], {"status": "closed"}
            else:
                note_id = args.get("note_id")
                if note_id is None:
                    raise ValueError("Provide note_id or set close=true.")
                note = state.notes.get(int(note_id))
                if note is None:
                    raise ValueError(f"Unknown note_id '{note_id}'.")
                state.tagging_target = note.id
                await ctx.refresh_tools()
                content, structured = [text_block(f"Tagging note #{note.id}.")], {
                    "status": "tagging",
                    "note": note.as_dict(),
                }
        case "notes_add_tag":
            require_task(state, "notes")
            tag = str(args.get("tag", "")).strip()
            if not tag:
                raise ValueError("Provide a non-empty tag.")
            note = await _tag_target(state, args)
            note.tags.add(tag)
            content, structured = [text_block(f"Tag '{tag}' added to note #{note.id}.")], {
                "note": note.as_dict()
            }
        case "notes_remove_tag":
            require_task(state, "notes")
            tag = str(args.get("tag", "")).strip()
            if not tag:
                raise ValueError("Provide a non-empty tag.")
            note = await _tag_target(state, args)
            if tag not in note.tags:
                raise ValueError(f"Tag '{tag}' is not present on note #{note.id}.")
            note.tags.remove(tag)
            content, structured = [text_block(f"Tag '{tag}' removed from note #{note.id}.")], {
                "note": note.as_dict()
            }
        case "mlops_generate_data":
            require_task(state, "mlops")
            n = int(args.get("n", 0))
            noise = float(args.get("noise", 0.0))
            if n < 10:
                raise ValueError("Request at least 10 samples.")
            if noise < 0:
                raise ValueError("Noise must be non-negative.")
            rng = random.Random(1337)
            data = [
                (idx / max(n - 1, 1), 3.5 * (idx / max(n - 1, 1)) + 1.2 + rng.gauss(0, noise))
                for idx in range(n)
            ]
            state.mlops_data = data
            state.mlops_weights = None
            state.mlops_metrics = None
            preview = [{"x": round(x, 3), "y": round(y, 3)} for x, y in data[: min(5, len(data))]]
            content, structured = [
                text_block(f"Generated {n} samples with noise sigma={noise}.")
            ], {"samples": n, "noise": noise, "preview": preview}
        case "mlops_train_baseline":
            require_task(state, "mlops")
            steps = int(args.get("steps", 0))
            if steps < 10:
                raise ValueError("Use at least 10 training steps.")
            if not state.mlops_data:
                raise ValueError("Generate data before training.")
            await ctx.info(f"Training baseline for {steps} iterations.")
            slope = intercept = 0.0
            lr = 0.1
            data = state.mlops_data
            for step in range(1, steps + 1):
                grad_slope = grad_intercept = 0.0
                for x_val, y_val in data:
                    err = slope * x_val + intercept - y_val
                    grad_slope += (2 / len(data)) * x_val * err
                    grad_intercept += (2 / len(data)) * err
                slope -= lr * grad_slope
                intercept -= lr * grad_intercept
                await ctx.progress(step, steps, f"Training step {step}/{steps}")
                if step % max(steps // 5, 1) == 0:
                    await asyncio.sleep(0)
            state.mlops_weights = (slope, intercept)
            state.mlops_metrics = compute_metrics(data, state.mlops_weights)
            content, structured = [
                text_block(f"Baseline fitted: y = {slope:.3f}x + {intercept:.3f}.")
            ], {
                "weights": {"slope": slope, "intercept": intercept},
                "samples": len(data),
            }
        case "mlops_report_metrics":
            require_task(state, "mlops")
            if not state.mlops_metrics:
                raise ValueError("Train the baseline before requesting metrics.")
            metrics = state.mlops_metrics
            content, structured = [
                text_block(json.dumps(metrics.model_dump(), indent=2))
            ], metrics.model_dump()
        case _:
            return [text_block(f"Unknown tool '{name}'.")]
    return content, structured


@server.list_tools()
async def list_tools(_: types.ListToolsRequest) -> types.ListToolsResult:
    ctx = server.request_context
    state = state_for(ctx.session)
    tools = []
    for name in visible_tools(state):
        meta = TOOL_INFO[name]
        tools.append(
            types.Tool(
                name=name,
                title=meta["desc"].split(".")[0],
                description=meta["desc"],
                inputSchema=meta.get("input", obj()),
                outputSchema=meta.get("output"),
            )
        )
    return types.ListToolsResult(tools=tools)


@server.call_tool()
async def call_tool_entry(
    name: str, arguments: dict[str, Any] | None
) -> (
    Sequence[types.ContentBlock] | dict[str, Any] | tuple[list[types.ContentBlock], dict[str, Any]]
):
    try:
        return await call_tool(name, arguments)
    except Exception as exc:  # noqa: BLE001
        return [text_block(f"{name} failed: {exc}")], {"error": str(exc), "tool": name}


@server.set_logging_level()
async def set_logging_level(level: types.LoggingLevel) -> None:
    state_for(server.request_context.session).log_level = level


async def main() -> None:
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(NotificationOptions(tools_changed=True)),
        )


if __name__ == "__main__":
    asyncio.run(main())
