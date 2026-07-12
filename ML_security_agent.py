import hashlib
import json
import os
import pickle
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
from ollama import chat


# ============================================================
# Security event produced by the ML-model monitor
# ============================================================

@dataclass
class MLSecurityEvent:
    event_type: str
    severity: str
    model_name: str
    description: str
    evidence: Dict[str, Any]
    previous_action: str = "None"
    previous_effectiveness: str = "Unknown"


# ============================================================
# ML-model security monitor
# ============================================================

class ModelSecurityMonitor:
    def __init__(
        self,
        model_path: str,
        model_name: str,
        trusted_hash: str,
        input_min: List[float],
        input_max: List[float],
        output_min: float,
        output_max: float,
        max_requests_per_minute: int = 100,
    ):
        self.model_path = model_path
        self.model_name = model_name
        self.trusted_hash = trusted_hash

        self.input_min = np.array(input_min, dtype=float)
        self.input_max = np.array(input_max, dtype=float)

        self.output_min = output_min
        self.output_max = output_max

        self.max_requests_per_minute = max_requests_per_minute

        self.request_history = defaultdict(deque)
        self.output_history = deque(maxlen=50)

    # --------------------------------------------------------
    # Check whether the deployed model file was modified
    # --------------------------------------------------------

    def calculate_model_hash(self) -> str:
        sha256 = hashlib.sha256()

        with open(self.model_path, "rb") as file:
            while True:
                block = file.read(4096)

                if not block:
                    break

                sha256.update(block)

        return sha256.hexdigest()

    def check_model_integrity(self) -> List[MLSecurityEvent]:
        current_hash = self.calculate_model_hash()

        if current_hash != self.trusted_hash:
            return [
                MLSecurityEvent(
                    event_type="Model integrity violation",
                    severity="Critical",
                    model_name=self.model_name,
                    description=(
                        "The deployed model file does not match the "
                        "trusted model version."
                    ),
                    evidence={
                        "trusted_hash": self.trusted_hash,
                        "current_hash": current_hash,
                    },
                )
            ]

        return []

    # --------------------------------------------------------
    # Check for abnormal or adversarial input values
    # --------------------------------------------------------

    def check_input_security(
        self,
        input_data: np.ndarray,
    ) -> List[MLSecurityEvent]:

        events = []
        input_data = np.asarray(input_data, dtype=float)

        if input_data.shape[-1] != len(self.input_min):
            events.append(
                MLSecurityEvent(
                    event_type="Invalid input dimensions",
                    severity="High",
                    model_name=self.model_name,
                    description=(
                        "The input feature count does not match the "
                        "expected ML-model input."
                    ),
                    evidence={
                        "received_features": int(input_data.shape[-1]),
                        "expected_features": int(len(self.input_min)),
                    },
                )
            )

            return events

        below_min = input_data < self.input_min
        above_max = input_data > self.input_max

        invalid_indices = np.where(below_min | above_max)[0]

        if len(invalid_indices) > 0:
            events.append(
                MLSecurityEvent(
                    event_type="Suspicious model input",
                    severity="High",
                    model_name=self.model_name,
                    description=(
                        "One or more communication-network features are "
                        "outside the validated operating range."
                    ),
                    evidence={
                        "input": input_data.tolist(),
                        "invalid_feature_indices": invalid_indices.tolist(),
                        "allowed_minimum": self.input_min.tolist(),
                        "allowed_maximum": self.input_max.tolist(),
                    },
                )
            )

        if np.isnan(input_data).any() or np.isinf(input_data).any():
            events.append(
                MLSecurityEvent(
                    event_type="Malformed model input",
                    severity="Critical",
                    model_name=self.model_name,
                    description=(
                        "NaN or infinite values were supplied to the ML model."
                    ),
                    evidence={
                        "input": input_data.tolist(),
                    },
                )
            )

        return events

    # --------------------------------------------------------
    # Detect excessive inference requests
    # --------------------------------------------------------

    def check_access_rate(
        self,
        client_id: str,
    ) -> List[MLSecurityEvent]:

        current_time = time.time()
        history = self.request_history[client_id]

        while history and current_time - history[0] > 60:
            history.popleft()

        history.append(current_time)

        if len(history) > self.max_requests_per_minute:
            return [
                MLSecurityEvent(
                    event_type="Model extraction or inference abuse",
                    severity="High",
                    model_name=self.model_name,
                    description=(
                        "A client exceeded the permitted number of "
                        "ML-model inference requests."
                    ),
                    evidence={
                        "client_id": client_id,
                        "requests_in_last_minute": len(history),
                        "maximum_allowed": self.max_requests_per_minute,
                    },
                )
            ]

        return []

    # --------------------------------------------------------
    # Check whether the ML model produced unsafe output
    # --------------------------------------------------------

    def check_output_security(
        self,
        model_output: float,
    ) -> List[MLSecurityEvent]:

        events = []

        if model_output < self.output_min or model_output > self.output_max:
            events.append(
                MLSecurityEvent(
                    event_type="Unsafe model output",
                    severity="Critical",
                    model_name=self.model_name,
                    description=(
                        "The communication-optimization model generated "
                        "an output outside the permitted operational range."
                    ),
                    evidence={
                        "model_output": float(model_output),
                        "minimum_allowed": self.output_min,
                        "maximum_allowed": self.output_max,
                    },
                )
            )

        if len(self.output_history) >= 10:
            historical_mean = np.mean(self.output_history)
            historical_std = np.std(self.output_history)

            if historical_std > 0:
                deviation = abs(model_output - historical_mean)

                if deviation > 3 * historical_std:
                    events.append(
                        MLSecurityEvent(
                            event_type="Abnormal model behavior",
                            severity="High",
                            model_name=self.model_name,
                            description=(
                                "The current model output differs substantially "
                                "from recent model behavior."
                            ),
                            evidence={
                                "current_output": float(model_output),
                                "historical_mean": float(historical_mean),
                                "historical_std": float(historical_std),
                            },
                        )
                    )

        self.output_history.append(float(model_output))

        return events


# ============================================================
# Local Ollama security reasoning agent
# ============================================================

class OllamaSecurityReasoner:
    def __init__(self, model: str = "gemma3:4b"):
        self.model = model

    def analyze_event(
        self,
        event: MLSecurityEvent,
    ) -> Dict[str, Any]:

        prompt = f"""
You are a cybersecurity assistant protecting machine-learning models
used for communication-network optimization.

A security monitor detected the following event:

{json.dumps(asdict(event), indent=2)}

Recommend a defensive response.

Important rules:

1. Focus specifically on protecting the ML model, its inputs, outputs,
   model file, inference interface, or training data.
2. Do not make communication-optimization predictions.
3. Do not claim that an action has already been executed.
4. Recommend model isolation, input rejection, rollback, access control,
   audit, or monitoring when appropriate.
5. Require human approval for model rollback, model isolation, IP
   blocking, account suspension, or service shutdown.
6. Return valid JSON only.

Return:

{{
  "security_issue": "identified ML-model security problem",
  "recommended_action": "primary defensive action",
  "justification": "reason for the action",
  "protected_component": "input, output, model file, API, or training data",
  "human_approval_required": true,
  "monitoring_action": "what should be monitored after mitigation"
}}
"""

        response = chat(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a defensive ML-model security assistant. "
                        "Return JSON only."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            format="json",
            options={
                "temperature": 0.1,
            },
        )

        return json.loads(response["message"]["content"])


# ============================================================
# Secure ML-model wrapper
# ============================================================

class SecureMLModel:
    def __init__(
        self,
        model_path: str,
        monitor: ModelSecurityMonitor,
        reasoner: OllamaSecurityReasoner,
    ):
        self.model_path = model_path
        self.monitor = monitor
        self.reasoner = reasoner

        with open(model_path, "rb") as file:
            self.model = pickle.load(file)

    def secure_predict(
        self,
        input_data: List[float],
        client_id: str,
    ) -> Dict[str, Any]:

        all_events = []

        # 1. Verify that the model has not been modified
        all_events.extend(
            self.monitor.check_model_integrity()
        )

        # 2. Check model access behavior
        all_events.extend(
            self.monitor.check_access_rate(client_id)
        )

        # 3. Validate the model input
        input_array = np.array(input_data, dtype=float)

        all_events.extend(
            self.monitor.check_input_security(input_array)
        )

        # Do not execute the model if a critical event is detected
        critical_events = [
            event
            for event in all_events
            if event.severity.lower() == "critical"
        ]

        if critical_events:
            recommendations = [
                self.reasoner.analyze_event(event)
                for event in critical_events
            ]

            return {
                "prediction_allowed": False,
                "model_output": None,
                "security_events": [
                    asdict(event) for event in all_events
                ],
                "security_recommendations": recommendations,
            }

        # 4. Run the actual communication-optimization model
        model_input = input_array.reshape(1, -1)
        model_output = self.model.predict(model_input)[0]

        # 5. Verify the model output
        output_events = self.monitor.check_output_security(
            float(model_output)
        )

        all_events.extend(output_events)

        recommendations = [
            self.reasoner.analyze_event(event)
            for event in all_events
        ]

        unsafe_output = any(
            event.severity.lower() == "critical"
            for event in output_events
        )

        return {
            "prediction_allowed": not unsafe_output,
            "model_output": (
                None if unsafe_output else float(model_output)
            ),
            "security_events": [
                asdict(event) for event in all_events
            ],
            "security_recommendations": recommendations,
        }


# ============================================================
# Helper for generating the trusted model hash
# ============================================================

def generate_trusted_hash(model_path: str) -> str:
    sha256 = hashlib.sha256()

    with open(model_path, "rb") as file:
        for block in iter(lambda: file.read(4096), b""):
            sha256.update(block)

    return sha256.hexdigest()


# ============================================================
# Example
# ============================================================

def main():

    model_path = "communication_model.pkl"

    if not os.path.exists(model_path):
        print(
            f"Model file '{model_path}' was not found.\n"
            "Save your trained communication-optimization model "
            "as communication_model.pkl."
        )
        return

    trusted_hash = generate_trusted_hash(model_path)

    print("Trusted model hash:")
    print(trusted_hash)

    monitor = ModelSecurityMonitor(
        model_path=model_path,
        model_name="Communication Optimization Model",
        trusted_hash=trusted_hash,

        # Example feature ranges:
        # [SINR, RSRP, UE speed, BS load]
        input_min=[-20, -140, 0, 0],
        input_max=[40, -40, 50, 1],

        # Example safe output range:
        # e.g., CIO value
        output_min=-6,
        output_max=6,

        max_requests_per_minute=100,
    )

    reasoner = OllamaSecurityReasoner(
        model="gemma3:4b"
    )

    secure_model = SecureMLModel(
        model_path=model_path,
        monitor=monitor,
        reasoner=reasoner,
    )

    result = secure_model.secure_predict(
        input_data=[
            500,       # Impossible SINR, Suspicios input
            -85,      # RSRP
            12,       # UE speed
            0.65,     # BS load
        ],
        client_id="edge-node-7",
    )

    print("\nSECURE ML-MODEL RESULT")
    print("=" * 60)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
