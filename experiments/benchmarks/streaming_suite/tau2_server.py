"""τ²-bench airline environment + evaluator as a JSON-lines stdin/stdout server.

Runs inside τ²-bench's own venv (Python 3.12/3.13), because this project needs Python >= 3.14 and τ² does not
install there. The agent side (`airline_bench.py`) starts it as a subprocess:

  experiments/benchmarks/data/tau2-bench/.venv/bin/python -I experiments/benchmarks/streaming_suite/tau2_server.py

One request per line, one JSON reply per line:
  {"cmd": "info"}                                  -> policy, agent instruction, tool schemas, task ids
  {"cmd": "reset", "task_id": "3"}                 -> fresh airline env for that task; user-simulator system prompt
  {"cmd": "say", "role": "assistant"|"user", "content": "..."}   -> appended to the trajectory
  {"cmd": "tool", "name": "...", "arguments": {...}}             -> runs the tool in the live env (args coerced by
                                                                    the tool's JSON schema); call + result recorded
  {"cmd": "evaluate", "termination": "user_stop"|"agent_stop"|"max_steps"|...}
        -> τ²'s own EnvironmentEvaluator (DB hash vs gold replay) × CommunicateEvaluator (substring scorer, no LLM),
           exactly as `evaluate_simulation(..., EvaluationType.ALL)` combines them for reward_basis [DB, COMMUNICATE];
           ActionEvaluator is reported as a diagnostic only (not in the airline reward basis).

Scoring is τ²'s code; only the agent and the user simulator are ours.
"""

from __future__ import annotations

import json
import sys
import uuid


def main() -> None:
    from loguru import logger

    logger.remove()
    logger.add(sys.stderr, level="WARNING")

    from tau2.agent.llm_agent import AGENT_INSTRUCTION
    from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.data_model.tasks import RewardType
    from tau2.domains.airline.environment import get_environment, get_tasks
    from tau2.environment.toolkit import get_tool_types
    from tau2.evaluator.evaluator_action import ActionEvaluator
    from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
    from tau2.evaluator.evaluator_env import EnvironmentEvaluator
    from tau2.user.user_simulator import UserSimulator

    tasks = {t.id: t for t in get_tasks("base")}
    probe_env = get_environment()
    schemas = {t.name: t.openai_schema for t in probe_env.get_tools()}
    scoring = CommunicateScoring(scorer=CommunicateScorer.SUBSTRING)

    def env_ctor(solo_mode: bool = False, **kw):
        return get_environment(solo_mode=solo_mode, **kw)

    def coerce(name: str, args: dict) -> dict:
        """The agent writes every parameter as text; decode JSON where the schema wants a non-string."""
        props = schemas.get(name, {}).get("function", {}).get("parameters", {}).get("properties", {})
        out = {}
        for k, v in args.items():
            spec = props.get(k, {})
            want_str = spec.get("type") == "string"
            if isinstance(v, str) and not want_str:
                s = v.strip()
                try:
                    v = json.loads(s)
                except json.JSONDecodeError:
                    low = s.lower()
                    if low in ("true", "false"):
                        v = low == "true"
            elif isinstance(v, str):
                v = v.strip()
            out[k] = v
        return out

    state: dict = {"task": None, "env": None, "traj": []}

    def handle(req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "info":
            return {"policy": probe_env.get_policy(), "agent_instruction": AGENT_INSTRUCTION,
                    "tools": list(schemas.values()), "task_ids": list(tasks)}
        if cmd == "reset":
            task = tasks[str(req["task_id"])]
            env = get_environment()
            init = task.initial_state
            if init is not None:
                env.set_state(initialization_data=init.initialization_data,
                              initialization_actions=init.initialization_actions,
                              message_history=init.message_history or [])
            state.update(task=task, env=env, traj=list(init.message_history or []) if init else [])
            user = UserSimulator(llm="local", instructions=str(task.user_scenario))
            return {"task_id": task.id, "user_system_prompt": user.system_prompt,
                    "purpose": (task.description.purpose if task.description else None)}
        if cmd == "say":
            cls = AssistantMessage if req["role"] == "assistant" else UserMessage
            state["traj"].append(cls(role=req["role"], content=req["content"]))
            return {"ok": True}
        if cmd == "tool":
            name = req["name"]
            args = coerce(name, req.get("arguments") or {})
            call = ToolCall(id=f"call_{uuid.uuid4().hex[:12]}", name=name, arguments=args, requestor="assistant")
            resp = state["env"].get_response(call)
            state["traj"].append(AssistantMessage(role="assistant", content=None, tool_calls=[call]))
            state["traj"].append(resp)
            return {"content": resp.content, "error": bool(resp.error), "arguments": args}
        if cmd == "evaluate":
            task, traj = state["task"], state["traj"]
            term = req.get("termination", "user_stop")
            n_tool = sum(1 for m in traj if getattr(m, "tool_calls", None))
            if term not in ("user_stop", "agent_stop"):  # as evaluate_simulation: premature end scores 0
                return {"reward": 0.0, "db": None, "communicate": None, "termination": term, "n_tool_calls": n_tool,
                        "note": f"terminated prematurely: {term}"}
            env_r = EnvironmentEvaluator.calculate_reward(environment_constructor=env_ctor, task=task,
                                                          full_trajectory=traj, solo_mode=False)
            com_r = CommunicateEvaluator.calculate_reward(task=task, full_trajectory=traj, scoring=scoring)
            try:
                act_r = ActionEvaluator.calculate_reward(task=task, full_trajectory=traj,
                                                         tool_types=get_tool_types(state["env"].tools))
                act = act_r.reward
            except Exception as e:  # diagnostic only
                act = f"error: {e}"
            basis = set(task.evaluation_criteria.reward_basis)
            reward = 1.0
            if basis & {RewardType.DB, RewardType.ENV_ASSERTION}:
                reward *= env_r.reward
            if RewardType.COMMUNICATE in basis:
                reward *= com_r.reward
            return {"reward": reward, "db": env_r.reward, "communicate": com_r.reward, "action": act,
                    "termination": term, "n_tool_calls": n_tool,
                    "communicate_checks": [c.model_dump() for c in (com_r.communicate_checks or [])]}
        raise ValueError(f"unknown cmd {cmd!r}")

    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            out = handle(json.loads(line))
        except Exception as e:
            out = {"exception": f"{type(e).__name__}: {e}"}
        sys.stdout.write(json.dumps(out, default=str) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
