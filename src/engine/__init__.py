"""Event-driven transcript processor and QA supervisor evaluator."""

from src.engine.processor import EventDrivenCopilotProcessor
from src.engine.qa_evaluator import QAEvaluator

__all__ = ["EventDrivenCopilotProcessor", "QAEvaluator"]
