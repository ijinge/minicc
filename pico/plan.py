"""Plan 模式：结构化任务规划、Drift 检测与再规划机制

核心概念：
1. Plan = 一组带状态的 TODO 步骤
2. Drift = 计划与现实的不一致信号
3. Replanning = 根据 Drift 信号调整计划
4. Observability = 全链路可观测（事件、指标、回调）
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable


# ──────────────────────────────────────────────
# 可观测性：事件系统
# ──────────────────────────────────────────────

class PlanEventType(str, Enum):
    """计划事件类型"""
    # 计划生命周期
    PLAN_CREATED = "plan_created"
    PLAN_UPDATED = "plan_updated"
    PLAN_VERSION_CREATED = "plan_version_created"
    # 步骤生命周期
    STEP_STARTED = "step_started"
    STEP_COMPLETED = "step_completed"
    STEP_FAILED = "step_failed"
    STEP_SKIPPED = "step_skipped"
    # Drift 相关
    DRIFT_DETECTED = "drift_detected"
    DRIFT_THRESHOLD_REACHED = "drift_threshold_reached"
    DRIFT_IGNORED = "drift_ignored"
    REPLANNING_REQUESTED = "replanning_requested"
    REPLANNING_EXECUTED = "replanning_executed"
    REPLANNING_LOOP_DETECTED = "replanning_loop_detected"
    # 指标快照
    METRICS_SNAPSHOT = "metrics_snapshot"


@dataclass
class PlanEvent:
    """计划事件（结构化记录）"""
    event_type: PlanEventType
    timestamp: float = field(default_factory=time.time)
    run_id: str = ""
    plan_version: int = 0
    step_id: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_type": self.event_type.value,
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "plan_version": self.plan_version,
            "step_id": self.step_id,
            "data": self.data,
        }


class PlanMetrics:
    """计划指标（用于监控和调试）"""

    def __init__(self):
        self.plan_created_count = 0
        self.plan_version_count = 0
        self.steps_completed = 0
        self.steps_failed = 0
        self.steps_skipped = 0
        self.drift_signals_total = 0
        self.drift_hard_count = 0
        self.drift_medium_count = 0
        self.drift_soft_count = 0
        self.replanning_total = 0
        self.replanning_partial = 0
        self.replanning_full = 0
        self.replanning_loop_count = 0
        self.drift_ignored_count = 0
        self.total_execution_time_ms = 0.0
        self.step_times: dict[str, float] = {}  # step_id -> duration_ms

    def snapshot(self) -> dict[str, Any]:
        return {
            "plan_created_count": self.plan_created_count,
            "plan_version_count": self.plan_version_count,
            "steps_completed": self.steps_completed,
            "steps_failed": self.steps_failed,
            "steps_skipped": self.steps_skipped,
            "step_success_rate": round(
                self.steps_completed / max(1, self.steps_completed + self.steps_failed) * 100, 1
            ),
            "drift_signals_total": self.drift_signals_total,
            "drift_hard_count": self.drift_hard_count,
            "drift_medium_count": self.drift_medium_count,
            "drift_soft_count": self.drift_soft_count,
            "replanning_total": self.replanning_total,
            "replanning_partial": self.replanning_partial,
            "replanning_full": self.replanning_full,
            "replanning_loop_count": self.replanning_loop_count,
            "drift_ignored_count": self.drift_ignored_count,
            "replan_rate": round(
                self.replanning_total / max(1, self.plan_version_count) * 100, 1
            ),
            "total_execution_time_ms": round(self.total_execution_time_ms, 2),
            "step_times": dict(self.step_times),
        }


# ──────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────

class PlanStepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"


class DriftSeverity(str, Enum):
    HARD = "hard"       # 目标改变、权限失效 → 立即停止旧计划
    MEDIUM = "medium"   # 关键证据冲突、关键步骤失败 → 局部再规划
    SOFT = "soft"       # 非关键证据波动 → 继续观察或阈值累计


class ReplanningScope(str, Enum):
    NONE = "none"           # 不需要重规划
    PARTIAL = "partial"     # 局部再规划（替换个别步骤）
    FULL = "full"           # 整链重做计划


@dataclass
class PlanStep:
    """计划中的单个步骤"""
    id: str
    title: str
    description: str = ""
    status: PlanStepStatus = PlanStepStatus.PENDING
    # 执行后填充
    result_summary: str = ""
    artifacts: list[str] = field(default_factory=list)  # 产出的文件/证据
    error: str = ""
    # 依赖关系
    depends_on: list[str] = field(default_factory=list)  # 依赖的步骤 ID
    # 元数据
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "status": self.status.value,
            "result_summary": self.result_summary,
            "artifacts": self.artifacts,
            "error": self.error,
            "depends_on": self.depends_on,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlanStep":
        return cls(
            id=d["id"],
            title=d["title"],
            description=d.get("description", ""),
            status=PlanStepStatus(d.get("status", "pending")),
            result_summary=d.get("result_summary", ""),
            artifacts=d.get("artifacts", []),
            error=d.get("error", ""),
            depends_on=d.get("depends_on", []),
            created_at=d.get("created_at", time.time()),
            updated_at=d.get("updated_at", time.time()),
        )


@dataclass
class DriftSignal:
    """Drift 信号"""
    severity: DriftSeverity
    trigger: str                # 触发原因，如 "evidence_conflict"
    description: str            # 人类可读的描述
    affected_steps: list[str] = field(default_factory=list)  # 受影响的步骤 ID
    timestamp: float = field(default_factory=time.time)
    # 软触发信号的累计计数（连续 N 次才升级为 medium）
    count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity.value,
            "trigger": self.trigger,
            "description": self.description,
            "affected_steps": self.affected_steps,
            "timestamp": self.timestamp,
            "count": self.count,
        }


@dataclass
class ReplanningRequest:
    """再规划请求（结构化记录为什么重规划）"""
    run_id: str
    current_plan_version: int
    trigger: str                # 触发原因
    scope: ReplanningScope      # 重规划范围
    affected_steps: list[str] = field(default_factory=list)
    signal_strength: str = "hard"   # hard / medium / soft
    continue_allowed: bool = False
    replan_budget_ms: int = 4000
    required_outcome: str = "new_plan_version"
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "current_plan_version": self.current_plan_version,
            "trigger": self.trigger,
            "scope": self.scope.value,
            "affected_steps": self.affected_steps,
            "signal_strength": self.signal_strength,
            "continue_allowed": self.continue_allowed,
            "replan_budget_ms": self.replan_budget_ms,
            "required_outcome": self.required_outcome,
            "timestamp": self.timestamp,
        }


@dataclass
class PlanVersion:
    """计划版本（显式化，方便复盘）"""
    version: int
    steps: list[PlanStep]
    supersedes: int = 0         # 替代的版本号
    reason: str = ""            # 为什么创建这个版本
    retained_artifacts: list[str] = field(default_factory=list)  # 保留的已有产物
    plan_diff: dict[str, Any] = field(default_factory=dict)  # 与上一版的差异
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "steps": [s.to_dict() for s in self.steps],
            "supersedes": self.supersedes,
            "reason": self.reason,
            "retained_artifacts": self.retained_artifacts,
            "plan_diff": self.plan_diff,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PlanVersion":
        return cls(
            version=d["version"],
            steps=[PlanStep.from_dict(s) for s in d.get("steps", [])],
            supersedes=d.get("supersedes", 0),
            reason=d.get("reason", ""),
            retained_artifacts=d.get("retained_artifacts", []),
            plan_diff=d.get("plan_diff", {}),
            created_at=d.get("created_at", time.time()),
        )


# ──────────────────────────────────────────────
# Plan 管理器
# ──────────────────────────────────────────────

class PlanManager:
    """
    Plan 模式管理器

    职责：
    1. 创建/更新/版本化计划
    2. 跟踪步骤执行状态
    3. 检测 Drift 信号
    4. 触发再规划
    5. 持久化到磁盘
    6. 全链路可观测（事件、指标、回调）
    """

    def __init__(self, workspace_root: str | Path | None = None):
        self.workspace_root = Path(workspace_root) if workspace_root else None
        self._current_plan: PlanVersion | None = None
        self._plan_history: list[PlanVersion] = []
        self._drift_signals: list[DriftSignal] = []
        self._replanning_requests: list[ReplanningRequest] = []
        self._soft_signal_counts: dict[str, int] = {}
        self._replanning_loop_count = 0
        self._last_replanning_time = 0.0

        # ── 可观测性 ──
        self.metrics = PlanMetrics()
        self._events: list[PlanEvent] = []
        self._callbacks: list[Callable[[PlanEvent], None]] = []
        self._step_start_times: dict[str, float] = {}

    # ── 计划创建与更新 ──

    def _emit(self, event_type: PlanEventType, **kwargs) -> PlanEvent:
        """发射事件并通知所有回调"""
        event = PlanEvent(
            event_type=event_type,
            run_id=kwargs.pop("run_id", ""),
            plan_version=kwargs.pop("plan_version", self._current_plan.version if self._current_plan else 0),
            step_id=kwargs.pop("step_id", ""),
            data=kwargs,
        )
        self._events.append(event)
        for cb in self._callbacks:
            try:
                cb(event)
            except Exception:
                pass
        return event

    def on_event(self, callback: Callable[[PlanEvent], None]) -> None:
        """注册事件回调函数"""
        self._callbacks.append(callback)

    def get_events(self, event_type: PlanEventType | None = None) -> list[PlanEvent]:
        """获取事件历史（可按类型过滤）"""
        if event_type:
            return [e for e in self._events if e.event_type == event_type]
        return list(self._events)

    def create_plan(
        self,
        steps: list[dict[str, Any]],
        reason: str = "initial",
        supersedes: int = 0,
        retained_artifacts: list[str] | None = None,
        plan_diff: dict[str, Any] | None = None,
    ) -> PlanVersion:
        """创建新计划版本"""
        version = len(self._plan_history) + 1
        plan_steps = []
        for s in steps:
            step = PlanStep(
                id=s.get("id", str(uuid.uuid4())[:8]),
                title=s["title"],
                description=s.get("description", ""),
                depends_on=s.get("depends_on", []),
            )
            plan_steps.append(step)

        plan = PlanVersion(
            version=version,
            steps=plan_steps,
            supersedes=supersedes,
            reason=reason,
            retained_artifacts=retained_artifacts or [],
            plan_diff=plan_diff or {},
        )

        self._current_plan = plan
        self._plan_history.append(plan)
        self._save_plan()

        # 可观测性
        self.metrics.plan_created_count += 1
        self.metrics.plan_version_count += 1
        self._emit(
            PlanEventType.PLAN_CREATED,
            plan_version=version,
            step_count=len(plan_steps),
            reason=reason,
            supersedes=supersedes,
        )
        return plan

    def update_step_status(
        self,
        step_id: str,
        status: PlanStepStatus,
        result_summary: str = "",
        artifacts: list[str] | None = None,
        error: str = "",
    ) -> PlanStep | None:
        """更新步骤状态"""
        if not self._current_plan:
            return None

        for step in self._current_plan.steps:
            if step.id == step_id:
                old_status = step.status
                step.status = status
                step.updated_at = time.time()
                if result_summary:
                    step.result_summary = result_summary
                if artifacts:
                    step.artifacts.extend(artifacts)
                if error:
                    step.error = error
                self._save_plan()

                # 可观测性
                if old_status == PlanStepStatus.IN_PROGRESS:
                    start = self._step_start_times.pop(step_id, None)
                    if start:
                        duration = (time.time() - start) * 1000
                        self.metrics.total_execution_time_ms += duration
                        self.metrics.step_times[step_id] = round(duration, 2)

                if status == PlanStepStatus.IN_PROGRESS:
                    self._step_start_times[step_id] = time.time()
                    self._emit(PlanEventType.STEP_STARTED, step_id=step_id, step_title=step.title)
                elif status == PlanStepStatus.COMPLETED:
                    self.metrics.steps_completed += 1
                    self._emit(
                        PlanEventType.STEP_COMPLETED,
                        step_id=step_id,
                        step_title=step.title,
                        result_summary=result_summary,
                        artifacts=artifacts or [],
                    )
                elif status == PlanStepStatus.FAILED:
                    self.metrics.steps_failed += 1
                    self._emit(
                        PlanEventType.STEP_FAILED,
                        step_id=step_id,
                        step_title=step.title,
                        error=error,
                    )
                elif status == PlanStepStatus.SKIPPED:
                    self.metrics.steps_skipped += 1
                    self._emit(
                        PlanEventType.STEP_SKIPPED,
                        step_id=step_id,
                        step_title=step.title,
                    )

                return step
        return None

    def get_pending_steps(self) -> list[PlanStep]:
        """获取待执行的步骤（按依赖顺序排序）"""
        if not self._current_plan:
            return []

        completed_ids = {
            s.id for s in self._current_plan.steps
            if s.status == PlanStepStatus.COMPLETED
        }

        pending = []
        for step in self._current_plan.steps:
            if step.status == PlanStepStatus.PENDING:
                # 检查依赖是否都已完成
                if all(dep_id in completed_ids for dep_id in step.depends_on):
                    pending.append(step)
        return pending

    def get_current_step(self) -> PlanStep | None:
        """获取当前正在执行的步骤"""
        if not self._current_plan:
            return None
        for step in self._current_plan.steps:
            if step.status == PlanStepStatus.IN_PROGRESS:
                return step
        return None

    def get_plan_text(self) -> str:
        """获取计划的可读文本（用于注入 prompt）"""
        if not self._current_plan:
            return "No active plan."

        lines = [f"Plan (v{self._current_plan.version}): {self._current_plan.reason}"]

        # ── 注入 DriftSignal 信息（让 LLM 知道需要重规划）──
        replan_req = self.should_replan()
        if replan_req:
            severity_icon = {
                "hard": "🔴",
                "medium": "🟡",
                "soft": "🟢",
            }.get(replan_req.signal_strength, "⚪")

            scope_desc = {
                ReplanningScope.FULL: "FULL (整链重做)",
                ReplanningScope.PARTIAL: "PARTIAL (局部替换)",
                ReplanningScope.NONE: "NONE",
            }.get(replan_req.scope, replan_req.scope)

            lines.append(
                f"  {severity_icon} DRIFT DETECTED: {replan_req.signal_strength.upper()} — "
                f"trigger: {replan_req.trigger}, scope: {scope_desc}"
            )
            lines.append(
                f"  ⚠️  You MUST call 'write_plan' to create a new plan version."
            )
        # ── 注入 loop 保护警告 ──
        if self._replanning_loop_count > 0:
            lines.append(
                f"  ⚠️  Replan loop detected ({self._replanning_loop_count}x in 30s), "
                f"replanning may be blocked."
            )
        # ── 注入软信号累计信息 ──
        if self._soft_signal_counts:
            pending = [
                f"{k}: {v}x"
                for k, v in self._soft_signal_counts.items()
            ]
            if pending:
                lines.append(f"  📊 Pending soft signals (not yet at threshold): {', '.join(pending)}")

        lines.append("")  # 空行分隔

        for i, step in enumerate(self._current_plan.steps, 1):
            status_icon = {
                PlanStepStatus.PENDING: "○",
                PlanStepStatus.IN_PROGRESS: "◉",
                PlanStepStatus.COMPLETED: "✓",
                PlanStepStatus.SKIPPED: "⊘",
                PlanStepStatus.FAILED: "✗",
            }.get(step.status, "?")
            lines.append(f"  {i}. [{status_icon}] {step.title}")
            if step.description:
                lines.append(f"     {step.description}")
            if step.result_summary:
                lines.append(f"     → {step.result_summary}")
            if step.error:
                lines.append(f"     ✗ {step.error}")
            # 如果是受影响的步骤，标记
            if replan_req and step.id in replan_req.affected_steps:
                lines.append(f"     ← affected by drift")
        return "\n".join(lines)

    # ── Drift 检测 ──

    def record_drift_signal(
        self,
        severity: DriftSeverity,
        trigger: str,
        description: str,
        affected_steps: list[str] | None = None,
    ) -> DriftSignal | None:
        """
        记录 Drift 信号，并返回是否需要重规划

        分层策略：
        - hard: 立即触发重规划
        - medium: 连续 2 次才触发
        - soft: 连续 3 次才触发
        """
        signal = DriftSignal(
            severity=severity,
            trigger=trigger,
            description=description,
            affected_steps=affected_steps or [],
        )
        self._drift_signals.append(signal)

        # 可观测性
        self.metrics.drift_signals_total += 1
        if severity == DriftSeverity.HARD:
            self.metrics.drift_hard_count += 1
        elif severity == DriftSeverity.MEDIUM:
            self.metrics.drift_medium_count += 1
        elif severity == DriftSeverity.SOFT:
            self.metrics.drift_soft_count += 1

        self._emit(
            PlanEventType.DRIFT_DETECTED,
            severity=severity.value,
            trigger=trigger,
            description=description,
            affected_steps=affected_steps or [],
        )

        # 软/中信号累计
        if severity in (DriftSeverity.SOFT, DriftSeverity.MEDIUM):
            key = f"{severity.value}:{trigger}"
            self._soft_signal_counts[key] = self._soft_signal_counts.get(key, 0) + 1
            count = self._soft_signal_counts[key]

            threshold = 3 if severity == DriftSeverity.SOFT else 2
            if count < threshold:
                # 未达到阈值，记录为忽略
                self.metrics.drift_ignored_count += 1
                self._emit(
                    PlanEventType.DRIFT_IGNORED,
                    severity=severity.value,
                    trigger=trigger,
                    count=count,
                    threshold=threshold,
                )
                return None

            # 达到阈值
            self._emit(
                PlanEventType.DRIFT_THRESHOLD_REACHED,
                severity=severity.value,
                trigger=trigger,
                count=count,
                threshold=threshold,
            )

        # 检查 replan loop 保护
        if self._is_replanning_loop():
            self.metrics.replanning_loop_count += 1
            self._emit(PlanEventType.REPLANNING_LOOP_DETECTED, loop_count=self._replanning_loop_count)
            return None

        return signal

    def _is_replanning_loop(self) -> bool:
        """检测是否进入重规划循环（短时间频繁重规划）"""
        now = time.time()
        if now - self._last_replanning_time < 30:  # 30 秒内
            self._replanning_loop_count += 1
            if self._replanning_loop_count >= 3:
                return True
        else:
            self._replanning_loop_count = 0
        return False

    def detect_drift_from_tool_result(
        self,
        tool_name: str,
        tool_args: dict,
        tool_result: str,
        current_step: PlanStep | None = None,
    ) -> DriftSignal | None:
        """
        从工具执行结果中自动检测 Drift 信号

        检测规则：
        1. 工具返回空结果但计划期望有数据 → medium
        2. 工具返回错误且步骤是关键路径 → medium
        3. 关键证据冲突（结果与初始假设不一致）→ medium/soft
        4. 用户明确修改目标（通过消息检测） → hard
        5. 权限/审批被拒绝 → hard
        """
        affected = [current_step.id] if current_step else []

        # 规则 1: 空结果 → MEDIUM
        if not tool_result or tool_result.strip() in ("", "[]", "{}", "null"):
            return self.record_drift_signal(
                DriftSeverity.MEDIUM,
                "empty_tool_result",
                f"Tool '{tool_name}' returned empty result, but plan expected data.",
                affected,
            )

        # 规则 2: 工具失败 → MEDIUM
        error_patterns = ["error:", "failed:", "not found", "denied", "unauthorized"]
        result_lower = tool_result.lower()
        if any(p in result_lower for p in error_patterns):
            return self.record_drift_signal(
                DriftSeverity.MEDIUM,
                "tool_failure",
                f"Tool '{tool_name}' failed: {tool_result[:200]}",
                affected,
            )

        # 规则 3: 证据冲突检测 → MEDIUM / SOFT
        # 关键证据冲突类型：
        #   a) 发现意外文件/结构（"found 0 results"，暗示与假设不符）
        #   b) 发现已有实现（"already exists", "already implemented"）
        #   c) 发现预期与实际不符（"expected X, got Y", "mismatch"）
        evidence_conflict_patterns = [
            # 发现意外结构
            "found 0 results",
            "not found in",           # 依赖的文件/模块不存在
            "does not exist",
            # 发现已有实现（重复工作）
            "already exists",
            "already implemented",
            "already has",
            "already defined",
            "already configured",
            # 预期与实际不符
            "expected",
            "mismatch",
            "conflicting",
            # 非关键警告
            "warning:",
            "deprecated",
        ]

        if any(p in result_lower for p in evidence_conflict_patterns):
            # 判断严重程度
            is_critical = any(p in result_lower for p in [
                "expected", "mismatch", "conflicting",
                "not found in", "does not exist",
                "already exists", "already implemented"
            ])
            severity = DriftSeverity.MEDIUM if is_critical else DriftSeverity.SOFT

            return self.record_drift_signal(
                severity,
                "evidence_conflict",
                f"Evidence conflict: tool result suggests plan assumption may be wrong: {tool_result[:200]}",
                affected,
            )

        # 规则 4: 审批拒绝 → HARD
        if "approval denied" in result_lower:
            return self.record_drift_signal(
                DriftSeverity.HARD,
                "approval_denied",
                f"Tool '{tool_name}' was denied approval.",
                affected,
            )

        return None

    def detect_drift_from_user_message(
        self,
        user_message: str,
    ) -> DriftSignal | None:
        """
        从用户消息中检测目标变更

        检测关键词：
        - 目标变更: "change", "modify", "instead", "actually", "no longer"
        - 取消: "cancel", "stop", "abort", "don't need"
        - 新增约束: "deadline", "budget", "must", "require"
        """
        msg_lower = user_message.lower()

        # 目标变更信号
        goal_change_patterns = [
            "change", "modify", "instead", "actually", "no longer",
            "改为", "改成", "不要", "不需要", "取消",
        ]
        if any(p in msg_lower for p in goal_change_patterns):
            return self.record_drift_signal(
                DriftSeverity.HARD,
                "goal_change",
                f"User message suggests goal change: {user_message[:200]}",
            )

        # 约束变更信号
        constraint_patterns = ["deadline", "budget", "must", "require", "截止", "预算", "必须"]
        if any(p in msg_lower for p in constraint_patterns):
            return self.record_drift_signal(
                DriftSeverity.MEDIUM,
                "constraint_change",
                f"User message suggests constraint change: {user_message[:200]}",
            )

        return None

    # ── 再规划 ──

    def should_replan(self) -> ReplanningRequest | None:
        """
        判断是否需要重规划，返回 ReplanningRequest 或 None

        决策逻辑：
        1. 有 hard 信号 → 整链重做
        2. 有 medium 信号（达阈值）→ 局部再规划
        3. 只有 soft 信号 → 不重规划
        """
        if not self._drift_signals:
            return None

        # 找最新的未处理信号
        latest = self._drift_signals[-1]

        if latest.severity == DriftSeverity.HARD:
            return ReplanningRequest(
                run_id="",
                current_plan_version=self._current_plan.version if self._current_plan else 0,
                trigger=latest.trigger,
                scope=ReplanningScope.FULL,
                affected_steps=latest.affected_steps,
                signal_strength="hard",
                continue_allowed=False,
            )
        elif latest.severity == DriftSeverity.MEDIUM:
            return ReplanningRequest(
                run_id="",
                current_plan_version=self._current_plan.version if self._current_plan else 0,
                trigger=latest.trigger,
                scope=ReplanningScope.PARTIAL,
                affected_steps=latest.affected_steps,
                signal_strength="medium",
                continue_allowed=True,
            )

        return None

    def execute_replanning(
        self,
        request: ReplanningRequest,
        new_steps: list[dict[str, Any]],
    ) -> PlanVersion:
        """
        执行再规划，创建新计划版本

        Args:
            request: 再规划请求
            new_steps: 新的步骤列表（由 LLM 生成）

        Returns:
            新的计划版本
        """
        if not self._current_plan:
            return self.create_plan(new_steps, reason=request.trigger)

        # 可观测性
        self._emit(
            PlanEventType.REPLANNING_REQUESTED,
            trigger=request.trigger,
            scope=request.scope.value,
            affected_steps=request.affected_steps,
            signal_strength=request.signal_strength,
        )

        # 计算 plan diff
        old_step_ids = {s.id for s in self._current_plan.steps}
        new_step_ids = {s.get("id", "") for s in new_steps}

        replaced = [s.id for s in self._current_plan.steps if s.id not in new_step_ids]
        retained = [s.id for s in self._current_plan.steps if s.id in new_step_ids]

        # 收集已完成的步骤产物
        completed_artifacts = []
        for step in self._current_plan.steps:
            if step.status == PlanStepStatus.COMPLETED and step.artifacts:
                completed_artifacts.extend(step.artifacts)

        plan_diff = {
            "replaced_steps": replaced,
            "retained_steps": retained,
            "retained_artifacts": list(set(completed_artifacts)),
        }

        self._last_replanning_time = time.time()
        self._replanning_requests.append(request)

        # 可观测性
        self.metrics.replanning_total += 1
        if request.scope == ReplanningScope.PARTIAL:
            self.metrics.replanning_partial += 1
        elif request.scope == ReplanningScope.FULL:
            self.metrics.replanning_full += 1

        new_plan = self.create_plan(
            steps=new_steps,
            reason=f"replan: {request.trigger}",
            supersedes=self._current_plan.version,
            retained_artifacts=list(set(completed_artifacts)),
            plan_diff=plan_diff,
        )

        self._emit(
            PlanEventType.REPLANNING_EXECUTED,
            plan_version=new_plan.version,
            supersedes=new_plan.supersedes,
            replaced_steps=replaced,
            retained_steps=retained,
        )

        return new_plan

    # ── 持久化 ──

    def _save_plan(self) -> None:
        """保存计划到磁盘"""
        if not self.workspace_root:
            return
        plan_dir = self.workspace_root / ".pico" / "plans"
        plan_dir.mkdir(parents=True, exist_ok=True)

        state = {
            "current_plan": self._current_plan.to_dict() if self._current_plan else None,
            "plan_history": [p.to_dict() for p in self._plan_history],
            "drift_signals": [s.to_dict() for s in self._drift_signals],
            "replanning_requests": [r.to_dict() for r in self._replanning_requests],
        }

        (plan_dir / "plan_state.json").write_text(
            json.dumps(state, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load_plan(self) -> bool:
        """从磁盘加载计划"""
        if not self.workspace_root:
            return False
        plan_path = self.workspace_root / ".pico" / "plans" / "plan_state.json"
        if not plan_path.exists():
            return False

        try:
            state = json.loads(plan_path.read_text(encoding="utf-8"))
            if state.get("current_plan"):
                self._current_plan = PlanVersion.from_dict(state["current_plan"])
            self._plan_history = [
                PlanVersion.from_dict(p) for p in state.get("plan_history", [])
            ]
            self._drift_signals = [
                DriftSignal(**s) for s in state.get("drift_signals", [])
            ]
            self._replanning_requests = [
                ReplanningRequest(**r) for r in state.get("replanning_requests", [])
            ]
            return True
        except Exception:
            return False

    # ── 统计 ──

    def get_stats(self) -> dict[str, Any]:
        """获取计划执行统计"""
        if not self._current_plan:
            return {"plan_active": False}

        total = len(self._current_plan.steps)
        completed = sum(1 for s in self._current_plan.steps if s.status == PlanStepStatus.COMPLETED)
        failed = sum(1 for s in self._current_plan.steps if s.status == PlanStepStatus.FAILED)
        pending = sum(1 for s in self._current_plan.steps if s.status == PlanStepStatus.PENDING)

        return {
            "plan_active": True,
            "plan_version": self._current_plan.version,
            "total_steps": total,
            "completed_steps": completed,
            "failed_steps": failed,
            "pending_steps": pending,
            "progress_pct": round(completed / total * 100, 1) if total else 0,
            "drift_signals_count": len(self._drift_signals),
            "replanning_count": len(self._replanning_requests),
            "replanning_loop_count": self._replanning_loop_count,
        }

    def get_metrics(self) -> dict[str, Any]:
        """获取完整指标快照"""
        snap = self.metrics.snapshot()
        snap.update(self.get_stats())
        return snap

    def get_event_timeline(self, limit: int = 50) -> list[dict[str, Any]]:
        """获取最近事件时间线"""
        events = self._events[-limit:]
        return [e.to_dict() for e in events]
