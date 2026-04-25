"""
Local Gradio UI for the agent pipeline.

Features:
  - Text input + Run button
  - Mode switcher (live / mock / replay)
  - Demo preset selector
  - Live output panels for plan, RAG context, executor answer, verification, memory, trace
  - Works fully in mock mode without a live LLM
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone

import gradio as gr

from pathlib import Path

from config import load_config, get_config
from api.schemas import DemoPreset
from api.demo_store import get_all_presets, get_preset_by_id
from mocks.mock_model import MockModelAdapter
from mocks.replay import ReplayOrchestrator, list_available_traces, load_trace
from agents.orchestrator import Orchestrator
from agents.schemas import TaskRequest

TRACES_DIR = Path(__file__).parent.parent / "traces"

logger = logging.getLogger("app")

# ── State ────────────────────────────────────────────────────────────────────

class UIState:
    """Lightweight state held between UI interactions."""
    last_trace = None
    last_session_id = None
    current_mode = "mock"
    preset_loaded = False


_state = UIState()


# ── Orchestrator builder ────────────────────────────────────────────────────

def _build_orch(mode: str):
    if mode == "mock":
        return Orchestrator(model_adapter=MockModelAdapter())
    if mode == "replay":
        return None  # replay uses its own path
    from models.model_adapter import get_adapter
    return Orchestrator(model_adapter=get_adapter())


# ── Run pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(
    user_input: str,
    session_id: str | None,
    mode: str,
    require_verification: bool,
) -> tuple:
    """
    Run the pipeline and return update tuples for all UI panels.
    Returns 8 values for 8 output components.
    """
    if not user_input or not user_input.strip():
        return ["", "", "", "", "", "", "", "Please enter a query."]

    sid = session_id.strip() or datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    task_request = TaskRequest(
        user_input=user_input.strip(),
        session_id=sid,
        user_role="student",
        require_verification=require_verification,
    )

    start = time.perf_counter()
    status_msg = ""
    plan_text = ""
    rag_context_text = ""
    executor_text = ""
    verification_text = ""
    memory_text = ""
    trace_text = ""
    error_msg = ""

    try:
        if mode == "replay":
            traces = list_available_traces(TRACES_DIR)
            if sid in traces:
                trace = load_trace(sid, TRACES_DIR)
            else:
                error_msg = f"No replay trace found for session '{sid}'. Available: {traces[:5]}"
                return _empty_outputs(error_msg)
        else:
            orch = _build_orch(mode)
            if orch is None:
                error_msg = f"Mode '{mode}' requires a live model. Please install and configure Ollama."
                return _empty_outputs(error_msg)
            trace = orch.run(task_request)

        latency = (time.perf_counter() - start) * 1000
        _state.last_trace = trace
        _state.last_session_id = trace.session_id
        _state.current_mode = mode

        # Format plan
        if trace.planner_output:
            po = trace.planner_output
            plan_lines = [f"**Task type:** {po.task_type.value if po.task_type else 'unknown'}",
                          f"**Safety decision:** `{po.safety_decision.value}`"]
            if po.safety_note:
                plan_lines.append(f"**Safety note:** {po.safety_note}")
            plan_lines.append("")
            plan_lines.append("**Plan steps:**")
            for step in (po.plan or []):
                plan_lines.append(f"  {step.step_id}. [{step.action}] {step.description}")
            plan_text = "\n".join(plan_lines)
        else:
            plan_text = "(no planner output)"

        # Format RAG context
        if trace.retrieval_context and trace.retrieval_context.chunks:
            ctx = trace.retrieval_context
            rag_lines = [f"Retrieved {ctx.total_count} chunk(s) "
                         f"(latency: {ctx.latency_ms:.0f} ms)", ""]
            for i, chunk in enumerate(ctx.chunks, 1):
                rag_lines.append(f"**Chunk {i}** (score: {chunk.score:.3f})")
                rag_lines.append(f"Source: {chunk.source}")
                rag_lines.append(chunk.text[:300] + ("…" if len(chunk.text) > 300 else ""))
                rag_lines.append("")
            rag_context_text = "\n".join(rag_lines)
        elif trace.retrieval_context:
            rag_context_text = "No relevant chunks found."
        else:
            rag_context_text = "RAG was not used in this run."

        # Format executor output
        if trace.executor_outputs:
            exec_lines = []
            for out in trace.executor_outputs:
                exec_lines.append(f"**Step {out.step_id}** — {out.steps_taken} step(s) used "
                                   f"({out.latency_ms:.0f} ms)")
                exec_lines.append(out.raw_response[:500])
                if out.context_used:
                    exec_lines.append(f"_Context used: {', '.join(out.context_used)}_")
                exec_lines.append("")
            executor_text = "\n".join(exec_lines)
        else:
            executor_text = "(no executor output)"

        # Format verification
        if trace.verification_result:
            vr = trace.verification_result
            ver_lines = [
                f"**Passed:** {'✅ Yes' if vr.passed else '❌ No'}",
                f"**Score:** {vr.score:.3f}",
            ]
            if vr.issues:
                ver_lines.append("**Issues:**")
                for issue in vr.issues:
                    sev = issue.get("severity", "?")
                    ver_lines.append(f"  - [{sev}] {issue.get('description', '')}")
                    fix = issue.get("suggested_fix")
                    if fix:
                        ver_lines.append(f"    → {fix}")
            if vr.corrected_response:
                ver_lines.append("")
                ver_lines.append("**Corrected response:**")
                ver_lines.append(vr.corrected_response[:300])
            verification_text = "\n".join(ver_lines)
        else:
            verification_text = "Verification was not requested."

        # Format memory
        if trace.memory_state:
            ms = trace.memory_state
            mem_lines = [
                f"**Session:** {ms.session_id}",
                f"**Task goal:** {ms.task_goal}",
                f"**Steps taken:** {ms.step_count}",
            ]
            if ms.key_conclusions:
                mem_lines.append("")
                mem_lines.append("**Key conclusions:**")
                for c in ms.key_conclusions:
                    mem_lines.append(f"  • {c}")
            if ms.warnings:
                mem_lines.append("")
                mem_lines.append("**Warnings:**")
                for w in ms.warnings:
                    mem_lines.append(f"  ⚠ {w}")
            if ms.failed_steps:
                mem_lines.append(f"**Failed steps:** {ms.failed_steps}")
            memory_text = "\n".join(mem_lines)
        else:
            memory_text = "No memory state."

        # Format trace summary
        event_count = len(trace.events) if trace.events else 0
        trace_text = (
            f"**Session ID:** `{trace.session_id}`\n"
            f"**Status:** `{trace.status}`\n"
            f"**Total latency:** {trace.total_latency_ms:.0f} ms\n"
            f"**Events logged:** {event_count}\n"
            f"**Safety decision:** `{trace.planner_output.safety_decision.value if trace.planner_output else 'N/A'}`\n"
            f"**Mode used:** `{mode}`\n"
        )
        if trace.events:
            trace_text += "\n**Recent events:**\n"
            for ev in trace.events[-5:]:
                ev_data = ev.model_dump() if hasattr(ev, "model_dump") else {}
                trace_text += f"  • {ev.event} ({(ev_data.get('latency_ms') or 0):.0f} ms)\n"

        status_msg = f"✅ Done in {latency:.0f} ms — mode: {mode}"

    except Exception as exc:
        error_msg = f"Error: {exc}"
        logger.error(f"UI run error: {exc}", extra={"user_input": user_input[:80], "mode": mode})

    return plan_text, rag_context_text, executor_text, verification_text, memory_text, trace_text, status_msg, error_msg


# ── Demo preset loader ────────────────────────────────────────────────────────

def load_preset(preset_id: str) -> tuple:
    """Load a demo preset into the UI fields."""
    if not preset_id or preset_id == "__none__":
        return "", "", "", False, gr.update(), ""

    try:
        preset = get_preset_by_id(preset_id)
    except ValueError:
        return "", "", "", False, gr.update(), f"Preset '{preset_id}' not found."

    _state.preset_loaded = True
    return (
        preset.user_input,
        preset.user_input[:12] + datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"),
        preset.expected_safety,
        True,
        gr.update(value="mock"),
        f"📋 Loaded: {preset.name} — {preset.description}",
    )


# ── Replay trace loader ──────────────────────────────────────────────────────

def load_replay_trace(trace_id: str) -> tuple:
    """Load a saved trace and display it in the UI."""
    if not trace_id:
        return _empty_outputs("Select a trace to replay.")

    try:
        trace = load_trace(trace_id)
    except FileNotFoundError:
        return _empty_outputs(f"Trace '{trace_id}' not found.")
    except Exception as exc:
        return _empty_outputs(f"Error loading trace: {exc}")

    return _format_trace_outputs(trace, "replay")


def _format_trace_outputs(trace, mode: str) -> tuple:
    """Re-format a loaded trace into UI panel updates."""
    plan_text = ""
    if trace.planner_output:
        po = trace.planner_output
        plan_lines = [f"**Task type:** {po.task_type.value if po.task_type else 'unknown'}",
                      f"**Safety:** `{po.safety_decision.value}`"]
        if po.plan:
            plan_lines.append("\n**Plan:**")
            for s in po.plan:
                plan_lines.append(f"  {s.step_id}. [{s.action}] {s.description}")
        plan_text = "\n".join(plan_lines)

    rag_lines = []
    if trace.retrieval_context and trace.retrieval_context.chunks:
        ctx = trace.retrieval_context
        rag_lines.append(f"Retrieved {ctx.total_count} chunk(s)")
        for i, c in enumerate(ctx.chunks, 1):
            rag_lines.append(f"\n**Chunk {i}** ({c.score:.3f}): {c.text[:200]}…")
    rag_text = "\n".join(rag_lines) if rag_lines else "No RAG context."

    exec_text = ""
    if trace.executor_outputs:
        exec_text = "\n\n".join(
            f"**Step {o.step_id}:** {o.raw_response[:300]}" for o in trace.executor_outputs
        )

    ver_text = ""
    if trace.verification_result:
        vr = trace.verification_result
        ver_text = f"Passed: {vr.passed} | Score: {vr.score:.3f}"
        if vr.issues:
            ver_text += "\nIssues:\n" + "\n".join(f"- {i['description']}" for i in vr.issues)

    mem_text = ""
    if trace.memory_state:
        ms = trace.memory_state
        mem_text = f"Session: {ms.session_id}\nGoal: {ms.task_goal}\n"
        if ms.key_conclusions:
            mem_text += "Conclusions:\n" + "\n".join(f"• {c}" for c in ms.key_conclusions)

    trace_text = (
        f"**Session:** `{trace.session_id}`\n"
        f"**Status:** `{trace.status}`\n"
        f"**Latency:** {trace.total_latency_ms:.0f} ms\n"
        f"**Mode:** `{mode}`"
    )

    return plan_text, rag_text, exec_text, ver_text, mem_text, trace_text, "", ""


def _empty_outputs(error: str = "") -> tuple:
    return ["", "", "", "", "", "", "", error or ""]


# ── Build UI ─────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    """Construct the Gradio interface."""
    presets = get_all_presets()
    preset_choices = ["__none__"] + [p.id for p in presets]
    preset_map = {p.id: p.name for p in presets}

    available_traces = list_available_traces(TRACES_DIR)

    with gr.Blocks(
        title="ML Agent Pipeline",
        theme="default",
    ) as demo:
        gr.Markdown("## ML Agent Pipeline — Stage 5")
        gr.Markdown(
            "_Works in mock mode without a live LLM. "
            "Set `runtime.mode: live` in config.yaml to use a real model._"
        )

        with gr.Row():
            # Left column: input controls
            with gr.Column(scale=1):
                mode_selector = gr.Radio(
                    choices=["mock", "live", "replay"],
                    value="mock",
                    label="Runtime mode",
                    info="mock = no LLM needed, replay = saved traces",
                )

                preset_dropdown = gr.Dropdown(
                    choices=preset_choices,
                    value="__none__",
                    label="Demo presets",
                    info="Load a pre-configured scenario",
                )

                trace_dropdown = gr.Dropdown(
                    choices=["__none__"] + available_traces,
                    value="__none__",
                    label="Replay trace",
                    info="Load a previously saved trace",
                )

                user_input = gr.Textbox(
                    label="Your query",
                    placeholder="Ask about the ML agent system…",
                    lines=3,
                )

                session_id_input = gr.Textbox(
                    label="Session ID (optional)",
                    placeholder="Leave blank to auto-generate",
                    lines=1,
                )

                verify_checkbox = gr.Checkbox(
                    label="Require verification",
                    value=False,
                )

                run_btn = gr.Button("▶ Run", variant="primary")
                demo_btn = gr.Button("🎭 Run Demo Preset")
                replay_btn = gr.Button("🔁 Load Replay Trace")

                status_box = gr.Markdown("")

            # Right column: output panels
            with gr.Column(scale=2):
                plan_box = gr.Markdown("**Plan** — not yet run")
                rag_box = gr.Markdown("**RAG context** — not yet run")
                executor_box = gr.Markdown("**Executor output** — not yet run")
                verification_box = gr.Markdown("**Verification** — not yet run")
                memory_box = gr.Markdown("**Memory** — not yet run")
                trace_box = gr.Markdown("**Trace** — not yet run")

                error_box = gr.Markdown("", visible=True)

        # ── Event handlers ─────────────────────────────────────────────────

        run_btn.click(
            fn=run_pipeline,
            inputs=[user_input, session_id_input, mode_selector, verify_checkbox],
            outputs=[plan_box, rag_box, executor_box, verification_box, memory_box, trace_box, status_box, error_box],
        )

        preset_dropdown.change(
            fn=load_preset,
            inputs=[preset_dropdown],
            outputs=[user_input, session_id_input, plan_box, verify_checkbox, mode_selector, status_box],
        )

        replay_btn.click(
            fn=load_replay_trace,
            inputs=[trace_dropdown],
            outputs=[plan_box, rag_box, executor_box, verification_box, memory_box, trace_box, status_box, error_box],
        )

        demo_btn.click(
            fn=lambda: load_preset(preset_dropdown.value),
            inputs=[],
            outputs=[user_input, session_id_input, plan_box, verify_checkbox, mode_selector, status_box],
        ).then(
            fn=run_pipeline,
            inputs=[user_input, session_id_input, mode_selector, verify_checkbox],
            outputs=[plan_box, rag_box, executor_box, verification_box, memory_box, trace_box, status_box, error_box],
        )

        return demo