from enum import Enum
from pydantic import BaseModel, Field
from pydantic import field_validator
from typing import Optional, List, Dict, Any, Literal
from datetime import datetime

# --- Enums and Schemas ---
class UrgencyLevel(str, Enum):
    EMERGENT = "emergent"
    URGENT = "urgent"
    ROUTINE = "routine"

class ConsentStatus(str, Enum):
    NOT_REQUIRED = "not_required"
    REQUIRED_MISSING = "required_missing"
    COMPLETED = "completed"

class PAStatus(str, Enum):
    NOT_REQUIRED = "not_required"
    REQUIRED_MISSING = "required_missing"
    APPROVED = "approved"

class SlotStatus(str, Enum):
    UNKNOWN = "unknown"
    CANDIDATE = "candidate"

class HITLAction(str, Enum):
    APPROVE = "approve"
    NONE = "none"

class HITLDecision(BaseModel):
    # Required by UI and api_server.py
    required: bool = False
    status: Literal["pending", "resolved"] = "resolved"
    
    # Tracking fields
    action: HITLAction = HITLAction.NONE
    requested_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    reviewer_role: Optional[str] = None
    last_comment: Optional[str] = None

class WorkflowPhase(str, Enum):
    ORDER_RECEIVED = "order_received"
    PREP_READINESS = "prep_readiness"
    CONSENT_CHECK = "consent_check"
    PA_CHECK = "pa_check"
    INTERVENTION = "intervention"
    ETA_PREDICTION = "eta_prediction"
    PRIORITY_ASSIGN = "priority_assign"
    READY_FOR_TRANSPORT = "ready_for_transport"
    EXECUTED = "executed"
    BLOCKED = "blocked"
    
class ClinicalIntent(str, Enum):
    SCHEDULED = "scheduled"
    SAME_DAY_ADDON = "same_day_addon"
    EMERGENT = "emergent_stat"

class ToolAction(BaseModel):
    tool: str
    status: str

class StepItem(BaseModel):
    step: str
    status: str
    blocking: bool = False

class AgentDecision(BaseModel):
    agent_id: str
    agent_role: str
    task_id: str
    decision: Dict[str, Any] = Field(default_factory=dict)
    steps: List[StepItem] = Field(default_factory=list)
    actions_taken: List[ToolAction] = Field(default_factory=list)
    confidence: float = 0.0
    handoff_to: Optional[str] = None
    ui_message: Optional[str] = None
    explanation_for_clinician: Optional[str] = None

class WorkflowTask(BaseModel):
    task_id: str
    category: Literal["clinical_prep", "consent", "financial", "logistics", "communication"]
    owner_role: str              # Owner role (RN, Coordinator, Radiology)
    action: str                  # Action to perform (Insert IV, Obtain consent)
    reason: str                  # Why this action is needed
    due_by: Optional[str] = None # Optional due time
    blocking: bool = False       # Whether workflow is blocked without this action
    auto_generated: bool = True

class ClinicalState(BaseModel):
    patient_id: str
    encounter_id: Optional[str] = None
    procedure_code: str
    procedure_display: str
    location: str

    # operational inputs
    vitals_summary: Optional[str] = None
    labs_summary: Optional[str] = None
    insurance_plan: Optional[str] = None
    comorbidities: Optional[List[str]] = Field(default_factory=list)
    allergies: Optional[List[str]] = Field(default_factory=list)

    ###intent: Optional[ClinicalIntent] = None
    intent: str = "scheduled"  # scheduled | same_day | emergent
    priority_score: float = 0.5
    override_reason: Optional[str] = None
    last_recomputed: Optional[datetime] = None

    triage_level: Optional[str] = None

    readiness_items_missing: List[str] = Field(default_factory=list)
    readiness_blocking: List[str] = Field(default_factory=list)

    consent_status: ConsentStatus = ConsentStatus.NOT_REQUIRED
    pa_status: PAStatus = PAStatus.NOT_REQUIRED

    eta_options: List[dict] = Field(default_factory=list)

    # For recording emergency downgrade decisions
    risk_notes: List[str] = Field(default_factory=list)

    has_reserved_slot: bool = False

class WorkflowState(BaseModel):
    phase: WorkflowPhase = WorkflowPhase.ORDER_RECEIVED
    step_count: int = 0
    last_agent: Optional[str] = None
    last_ui_message: Optional[str] = None
    last_explanation: Optional[str] = None

class ClinicalBlackboard(BaseModel):
    clinical_state: ClinicalState
    workflow_state: WorkflowState
    hitl_state: HITLDecision
    agent_history: List[AgentDecision] = Field(default_factory=list)

    # Operational layer
    task_queue: List[WorkflowTask] = Field(default_factory=list)

    # Explainability trace
    reasoning_trace: List[Dict[str, Any]] = Field(default_factory=list)

    @field_validator("reasoning_trace", mode="before")
    @classmethod
    def enforce_structured_trace(cls, v):
        if isinstance(v, list):
            cleaned = []
            for item in v:
                if isinstance(item, dict):
                    cleaned.append(item)
            return cleaned
        return []
