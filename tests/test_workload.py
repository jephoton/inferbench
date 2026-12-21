import pytest

from inferbench.workload import WorkloadConfig, generate_workload


def test_generate_workload_is_byte_deterministic() -> None:
    cfg = WorkloadConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        seed=42,
        num_requests=8,
        prompt_words=64,
        max_tokens=128,
    )

    run1 = generate_workload(cfg)
    run2 = generate_workload(cfg)

    assert len(run1) == 8
    assert run1 == run2
    assert all(spec.model == "Qwen/Qwen2.5-3B-Instruct" for spec in run1)
    assert all(spec.max_tokens == 128 for spec in run1)
    assert all(spec.ignore_eos is True for spec in run1)
    assert all(spec.temperature == 0.0 for spec in run1)


def test_generate_workload_gives_every_request_a_unique_leading_prefix() -> None:
    cfg = WorkloadConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        seed=7,
        num_requests=16,
        prompt_words=48,
        max_tokens=64,
    )

    specs = generate_workload(cfg)

    leading_prefixes = [spec.prompt.split("]", 1)[0] + "]" for spec in specs]
    assert len(set(leading_prefixes)) == 16
    assert leading_prefixes[0].startswith("[req-0001 seed-7]")
    assert leading_prefixes[-1].startswith("[req-0016 seed-7]")
    assert len({spec.prompt for spec in specs}) == 16


def test_generate_workload_changes_content_for_different_seeds_and_tags() -> None:
    base = WorkloadConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        seed=1,
        num_requests=4,
        prompt_words=40,
        max_tokens=32,
    )
    other_seed = WorkloadConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        seed=2,
        num_requests=4,
        prompt_words=40,
        max_tokens=32,
    )

    specs_a = generate_workload(base)
    specs_b = generate_workload(other_seed)
    warmup = generate_workload(base, prefix_tag="warmup")

    assert [s.prompt for s in specs_a] != [s.prompt for s in specs_b]
    assert warmup[0].prompt.startswith("[warmup-0001 seed-1]")
    assert {s.prompt for s in warmup}.isdisjoint({s.prompt for s in specs_a})


def test_generate_workload_respects_prompt_word_count() -> None:
    cfg = WorkloadConfig(
        model="Qwen/Qwen2.5-3B-Instruct",
        seed=99,
        num_requests=5,
        prompt_words=100,
        max_tokens=64,
    )

    specs = generate_workload(cfg)
    for spec in specs:
        assert len(spec.prompt.split()) == 100


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"num_requests": 0}, "num_requests"),
        ({"num_requests": -1}, "num_requests"),
        ({"prompt_words": 0}, "prompt_words"),
        ({"prompt_words": 3}, "prompt_words"),
        ({"max_tokens": 0}, "max_tokens"),
    ],
)
def test_workload_config_rejects_invalid_bounds(kwargs: dict, match: str) -> None:
    params = {
        "model": "Qwen/Qwen2.5-3B-Instruct",
        "seed": 42,
        "num_requests": 4,
        "prompt_words": 32,
        "max_tokens": 64,
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        WorkloadConfig(**params)
