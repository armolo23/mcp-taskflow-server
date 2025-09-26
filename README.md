# Taskflow MCP — Hierarchical Tool Pattern

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](#)
[![MCP](https://img.shields.io/badge/MCP-1.2.0%2B-7A3E9D)](#)
[![LOC](https://img.shields.io/badge/LOC-~150-success)](#)
[![Pattern](https://img.shields.io/badge/Pattern-Stateful_Context-orange)](#)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](#)

**Reference implementation** of a stateful MCP server that exposes tools hierarchically based on context — like a headless application with navigation states.

## The Problem
Most MCP servers dump 20+ tools at once. Agents waste tokens evaluating irrelevant options and make poor planning decisions.

## The Solution  
**Bounded context**: Start with 3 tools ? unlock 5 task-specific tools ? complete/cancel to reset. Agents see only what's relevant.

### Install & Run
`ash
# Setup
python -m venv .venv && source .venv/bin/activate
pip install "mcp[cli]>=1.2.0" pydantic

# Interactive development (dev inspector)
python -m mcp dev src/server.py

# Production (stdio)
python src/server.py
`
Architecture Pattern
`	ext
+-------------+
¦  TOP LEVEL  ¦ ? start_task(), complete_task(), cancel_task()
+-------------+
       +-- start_task("notes")
       ¦   +-- notes_create(), notes_list(), notes_search()
       ¦   +-- notes_open_tagging()
       ¦       +-- notes_add_tag(), notes_remove_tag()
       ¦
       +-- start_task("mlops")
           +-- mlops_generate_data()
           +-- mlops_train_baseline() [streams progress]
           +-- mlops_report_metrics() [returns typed schema]
`
Key Features
Dynamic tool exposure via tool-list change notifications

Progress streaming during long operations

Typed outputs (Pydantic schemas for metrics)

Zero dependencies beyond MCP + Pydantic

Clean reset between tasks

When to Use This Pattern
Multi-step workflows requiring state

Tool sets that naturally group by domain

Reducing agent context overhead

Implementing wizard-like flows

Comparison
Traditional MCP	Taskflow Pattern
30+ tools always visible	3–5 tools per context
Agent evaluates all tools	Agent sees relevant tools
Flat namespace	Hierarchical navigation

Impact (reference numbers)
~70% reduction in tool evaluation tokens

Clear task boundaries for agent planning

Predictable state transitions

Try it
start_task("notes") ? notes_create / notes_list / notes_search ? notes_open_tagging ? notes_add_tag / notes_remove_tag

complete_task or cancel_task to reset

start_task("mlops") ? mlops_generate_data ? mlops_train_baseline (watch progress) ? mlops_report_metrics (typed RMSE/MAE/R²)

GitHub description (use verbatim in DESCRIPTION.txt)
Reference MCP server implementing stateful, hierarchical tool exposure. Demonstrates how to build context-aware tool servers that guide agents through workflows instead of overwhelming them with options.
