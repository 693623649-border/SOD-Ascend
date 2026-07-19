import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import datasets

MODULE_PATH = Path(__file__).parents[3] / "examples" / "SOD" / "sod_data.py"
SPEC = spec_from_file_location("sod_data", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
SOD_DATA = module_from_spec(SPEC)
SPEC.loader.exec_module(SOD_DATA)


def test_eval_reward_schema_can_be_concatenated():
    rows = [
        {"data_source": "aime2024", "Problem": "p", "Answer": 42},
        {"data_source": "aime2025", "problem": "p", "answer": "007"},
        {"data_source": "gpqa_diamond", "problem": "p", "solution": "A", "domain": "physics"},
    ]
    normalized = [SOD_DATA.normalize_open_agentrl_row(row) for row in rows]
    parts = [datasets.Dataset.from_list([row]) for row in normalized]

    combined = datasets.concatenate_datasets(parts)

    assert len(combined) == 3
    assert combined[0]["reward_model"] == {"ground_truth": "42", "style": "rule"}
    assert combined[1]["reward_model"]["ground_truth"] == "007"


def test_structured_code_ground_truth_round_trips_through_json():
    ground_truth = {"inputs": ["1\n"], "outputs": ["2\n"]}
    normalized = SOD_DATA.normalize_open_agentrl_row(
        {
            "data_source": "livecodebench_v6",
            "problem": "double it",
            "reward_model": {"ground_truth": ground_truth, "style": "code"},
        }
    )

    assert json.loads(normalized["reward_model"]["ground_truth"]) == ground_truth
    assert normalized["reward_model"]["style"] == "code"
