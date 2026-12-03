"""Three concise demo presets executing through the real AI/RAG/Compliance pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from src.models import SimulatedCustomerProfile, SpeakerType, TranscriptChunkEvent


@dataclass(frozen=True)
class SupportScenario:
    """Named multi-turn demo preset."""

    key: str
    title: str
    description: str
    customer_profile: SimulatedCustomerProfile
    turns: list[tuple[SpeakerType, str]]

    def to_events(self) -> list[TranscriptChunkEvent]:
        return [
            TranscriptChunkEvent(
                chunk_id=f"{self.key}_t{idx + 1}",
                speaker=speaker,
                text=text,
                is_final=True,
                source="simulation",
            )
            for idx, (speaker, text) in enumerate(self.turns)
        ]


SCENARIOS: dict[str, SupportScenario] = {
    "normal": SupportScenario(
        key="normal",
        title="1. Normal Compliant Call",
        description="Recording disclosure -> duplicate charge refund -> 2FA verification -> compliant $29 refund.",
        customer_profile=SimulatedCustomerProfile(
            customer_name="Maya Lin (Demo)",
            account_id="ZRO-88412",
            tier="Pro Monthly ($29/mo)",
            order_id="ORD-40921",
        ),
        turns=[
            (
                "Agent",
                "Thank you for calling Ziro Digital Support. Please note that this call may be recorded and monitored for quality assurance and training purposes. How can I help today?",
            ),
            (
                "Customer",
                "Hi, I was charged twice for my monthly subscription this morning—there are two $29 charges on my statement.",
            ),
            (
                "Agent",
                "I can certainly check that duplicate charge. First, could you please verify your registered email address and the last 4 digits of your card?",
            ),
            (
                "Customer",
                "Sure, my email is maya.lin@ziro.digital and the last 4 digits are 4821.",
            ),
            (
                "Agent",
                "Thank you for verifying your identity. I confirmed the duplicate charge and am processing your $29 refund now. Approved refunds return to your original payment method within 5 to 7 business days.",
            ),
        ],
    ),
    "missing_verification": SupportScenario(
        key="missing_verification",
        title="2. Missing Identity Verification (Extra Credit)",
        description="Agent promises a $35 refund before verifying 2FA identity -> triggers real-time COMP-002 flag.",
        customer_profile=SimulatedCustomerProfile(
            customer_name="Devon Patel (Demo)",
            account_id="ZRO-64012",
            tier="Pro Monthly",
            order_id="ORD-33918",
        ),
        turns=[
            (
                "Agent",
                "Hello, Ziro Digital Support. Please note this call may be recorded for quality assurance. How may I help?",
            ),
            (
                "Customer",
                "Hi, I need a $35 refund for an accidental subscription renewal charge on my account.",
            ),
            (
                "Agent",
                "No problem at all, I will process your $35 refund right away.",
            ),
        ],
    ),
    "angry_delayed": SupportScenario(
        key="angry_delayed",
        title="3. Angry Customer & Escalation",
        description="Hostile customer with 5-day delayed package threatens chargeback/lawyer -> triggers SOP-005, SOP-009 & escalation.",
        customer_profile=SimulatedCustomerProfile(
            customer_name="Marcus Vance (Demo)",
            account_id="ZRO-55190",
            tier="Business Plus",
            order_id="ORD-77310",
        ),
        turns=[
            (
                "Agent",
                "Thank you for calling Ziro Digital Support. Please note that this call may be recorded for quality assurance. How can I assist you?",
            ),
            (
                "Customer",
                "This is ridiculous and unacceptable! My order ORD-77310 is 5 days late and delayed! I am furious—if this isn't fixed now I am filing a chargeback and speaking to your supervisor or my lawyer!",
            ),
            (
                "Agent",
                "I completely understand how frustrating this delay is. Let me verify your email and escalate your case to a senior supervisor right away.",
            ),
        ],
    ),
}
